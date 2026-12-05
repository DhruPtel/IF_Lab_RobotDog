"""What the dog sees and how far away: the camera gives the bearing, the lidar
gives the distance.

  objects() -> [{label, bearing_deg, distance_m, distance_source, confidence, box}], nearest first

Distance: lidar first. If the lidar has nothing (or is down), and the camera
is calibrated (CAMERA_HEIGHT_M, CAMERA_TILT_DEG), the camera estimates it
from where the box's bottom edge meets the floor (ground_distance): flat
floor, object standing on it, bottom edge visible. distance_source says which.

YOLOv8n (COCO, ~6 MB, CPU, ~45 ms a frame) finds things in the latest frame;
each box's centre becomes a bearing through the calibrated lens model
(vision.Camera, from ./run.sh camcal: focal length + distortion),
and the lidar sector around that bearing (ranging.Snapshot.hit) gives the
distance. COCO knows person, chair, couch, dining table, potted plant, tv,
laptop, backpack, ... but has NO door and NO wall: openings stay a geometry
question. objects() is for things; ranging.gap_width() is for gaps.

Runs fully offline (AP mode, no internet): weights from models/yolov8n.pt,
YOLO_OFFLINE set before ultralytics is imported, and nothing here imports
llm.py. ultralytics/torch are imported lazily, so scripts that never detect
don't pay the ~2 s import.

Conventions (as ranging.py): bearing degrees relative to the heading, 0 =
ahead, POSITIVE = LEFT; bearing and distance are from the body centre, i.e.
what turn() rotates about. agent.py flips the sign for its tools.

Known limits:
  - distance_m is the nearest lidar return in the box's sector, 0.15-1.0 m
    above the floor, within ~3 m. Something in front of the object, or an
    object outside that height band (a TV on a wall), gives the wrong or no
    distance. None = the lidar sees nothing there.
  - the lens is barrel-distorted: bearings are only right across the whole
    frame once the checkerboard calibration exists (it models the distortion).
  - from dog height, chairs are mostly legs: on the 11-15 recording yolov8n
    called the same chairs "chair" and "bicycle" about equally often.

`python vision.py` checks the bearing/distance geometry in the synthetic room.
"""
import math
import os
import threading
from pathlib import Path

import numpy as np

from mapping import wrap_deg

# ─── Configuration ───────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent
CALIB_PATH = ROOT / "models" / "camera_calib.json"   # written by ./run.sh camcal (checkerboard)
CAMERA_FORWARD_M = 0.30  # camera ahead of the body centre. ESTIMATE from the Go2's shape;
                         # tape-measure it. Only matters for objects closer than ~1.5 m.
CAMERA_HEIGHT_M = None   # lens centre above the floor, dog standing. NOT MEASURED: tape it.
CAMERA_TILT_DEG = None   # optical axis below horizontal, dog standing. NOT MEASURED: fitted
                         # by ./run.sh camdist from taped distances (paste its printed line).
MODEL_PATH = ROOT / "models" / "yolov8n.pt"
CONF_MIN = 0.35          # drop detections below this confidence
# yolov8n at dog height in an office: these labels were (almost) always wrong (12-04 recordings:
# refrigerator 13x on glass doors/panels, surfboard 6x, airplane, train). Keep only if this sure.
UNLIKELY_INDOORS = {"refrigerator": 0.85, "surfboard": 0.9, "airplane": 0.9, "train": 0.9, "boat": 0.9,
                    "bus": 0.9, "truck": 0.9, "car": 0.9, "skis": 0.9, "snowboard": 0.9, "kite": 0.9,
                    "oven": 0.8, "couch": 0.6}
DETECT_WIDTH = 640       # frames are scaled to this width before detection
DETECT_THREADS = 2       # torch CPU threads
SECTOR_MIN_DEG, SECTOR_MAX_DEG = 2.0, 10.0   # distance lookup: central half of the box, clamped
# ─────────────────────────────────────────────────────────────────────


class FovNotMeasured(Exception):
    """No camera model: run ./run.sh camcal."""


class Camera:
    """Pixel -> ray through the lens. Either the checkerboard calibration
    (models/camera_calib.json from ./run.sh camcal: focal length AND the
    lens distortion, standard or fisheye model) or a plain pinhole from an
    HFOV (tests). ray() returns normalised pinhole coordinates (x right,
    y down, per unit forward) at ANY image size with the calibration's
    aspect ratio: pixels are scaled to the calibrated size first."""

    def __init__(self, kind, size=None, K=None, D=None, hfov_deg=None, source=None):
        self.kind, self.size, self.K, self.D = kind, size, K, D
        self.hfov_deg, self.source = hfov_deg, source

    @classmethod
    def pinhole(cls, hfov_deg):
        return cls("pinhole", hfov_deg=hfov_deg, source=f"pinhole {hfov_deg} deg")

    @classmethod
    def from_dict(cls, d):
        return cls(d["model"], tuple(d["size"]), np.array(d["K"], float), np.array(d["D"], float),
                   hfov_deg=d.get("hfov_deg"), source=f"{d['model']} calibration, rms {d.get('rms_px')} px")

    @classmethod
    def load(cls, path=CALIB_PATH):
        import json
        path = Path(path)
        return cls.from_dict(json.loads(path.read_text())) if path.exists() else None

    def ray(self, x, y, width, height):
        if self.kind == "pinhole":
            f = (width / 2) / math.tan(math.radians(self.hfov_deg) / 2)
            return (x - width / 2) / f, (y - height / 2) / f
        import cv2
        p = np.array([[[x * self.size[0] / width, y * self.size[1] / height]]], np.float64)
        if self.kind == "fisheye":
            n = cv2.fisheye.undistortPoints(p, self.K, self.D)
        else:       # default undistortPoints stops after 5 iterations: ~0.2 deg off at strong distortion
            n = cv2.undistortPoints(p, self.K, self.D, R=None, P=None,
                                    criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10))
        return float(n[0, 0, 0]), float(n[0, 0, 1])

    def bearing(self, x, y, width, height):
        """Camera bearing of a pixel, degrees, + = LEFT."""
        return -math.degrees(math.atan(self.ray(x, y, width, height)[0]))


CAMERA = Camera.load()                                   # None until ./run.sh camcal has run
CAMERA_HFOV_DEG = CAMERA.hfov_deg if CAMERA else None    # for gating/printing; the model is CAMERA


class Detector:
    """YOLOv8n, loaded on first use (or warm()). Thread-safe: one inference at
    a time, so it can run in asyncio.to_thread beside the motion loops."""

    def __init__(self, path=MODEL_PATH, conf=CONF_MIN):
        self.path, self.conf = Path(path), conf
        self.model = None
        self.lock = threading.Lock()

    def warm(self):
        with self.lock:
            if self.model is None:
                if not self.path.exists():
                    raise FileNotFoundError(f"{self.path} missing (see README: models/yolov8n.pt)")
                os.environ.setdefault("YOLO_OFFLINE", "1")
                import torch
                torch.set_num_threads(DETECT_THREADS)       # leave cores for the asyncio loop
                from ultralytics import YOLO
                self.model = YOLO(str(self.path))
                self.model.predict(np.zeros((64, 64, 3), np.uint8), verbose=False)   # first call is slow
        return self

    def detect(self, image):
        """image: PIL image. Returns [(label, conf, (x0, y0, x1, y1))] in its pixels."""
        self.warm()
        with self.lock:
            r = self.model.predict(image, verbose=False, conf=self.conf)[0]
        out = []
        for c, p, xyxy in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
            lab = r.names[int(c)]
            if p < UNLIKELY_INDOORS.get(lab, 0.0):
                continue                     # 12-04: glass panels/doors read as "refrigerator" (13x in 162 frames)
            out.append((lab, float(p), tuple(float(v) for v in xyxy)))
        return out


def frame_image(frame, width=DETECT_WIDTH):
    img = frame.to_image()
    return img.resize((width, round(img.height * width / img.width)))


def ground_distance(x, y_bottom, width, height, camera, cam_h, tilt_deg, cam_forward=CAMERA_FORWARD_M):
    """Camera-only range: where the ray through pixel (x, y_bottom) - the
    bottom edge of an object standing on the floor - meets a flat floor.
    No roll; tilt = optical axis below horizontal. Returns {distance_m,
    bearing_deg} from the BODY CENTRE (+ = left), or None if that ray points
    at or above the horizon (no floor hit)."""
    dx, dy = camera.ray(x, y_bottom, width, height)                # x right, y down, per unit forward
    t = math.radians(tilt_deg)
    down = dy * math.cos(t) + math.sin(t)
    if down <= 1e-6:
        return None
    k = cam_h / down
    fwd, right = k * (math.cos(t) - dy * math.sin(t)), k * dx
    a, b = fwd + cam_forward, -right
    return {"distance_m": round(math.hypot(a, b), 3), "bearing_deg": round(math.degrees(math.atan2(b, a)), 1)}


def fit_tilt(rows, width, height, camera, cam_h, cam_forward=CAMERA_FORWARD_M):
    """Least-squares camera tilt (deg) from rows of (x, y_bottom, true distance
    from body centre). The rays are computed once; the tilt is brute-forced
    over -10..45 deg in 0.01 steps (no local minima). Returns (tilt_deg, rms_m)."""
    rays = [(camera.ray(x, yb, width, height), true) for x, yb, true in rows]
    best = None
    for t in np.arange(-10.0, 45.0, 0.01):
        tr = math.radians(t)
        errs = []
        for (dx, dy), true in rays:
            down = dy * math.cos(tr) + math.sin(tr)
            if down <= 1e-6:
                errs.append(1e3)
                continue
            k = cam_h / down
            errs.append(math.hypot(k * (math.cos(tr) - dy * math.sin(tr)) + cam_forward, k * dx) - true)
        rms = math.sqrt(sum(e * e for e in errs) / len(errs))
        if best is None or rms < best[1]:
            best = (round(float(t), 2), rms)
    return best


def objects_from(detections, width, height, snapshot, camera, cam_forward=CAMERA_FORWARD_M):
    """Pure geometry: detections [(label, conf, box)] in a width x height
    image + a ranging.Snapshot (None = no lidar) + a Camera -> objects,
    nearest first (no distance last). Bearing and distance are from the
    body centre."""
    if camera is None:
        raise FovNotMeasured("camera not calibrated yet: run ./run.sh camcal (checkerboard)")
    out = []
    for label, conf, (x0, y0, x1, y1) in detections:
        ym = (y0 + y1) / 2
        cam = camera.bearing((x0 + x1) / 2, ym, width, height)
        span = abs(camera.bearing(x0, ym, width, height) - camera.bearing(x1, ym, width, height))
        sector = min(max(span / 2, SECTOR_MIN_DEG), SECTOR_MAX_DEG)
        hit = snapshot.hit(cam, sector, origin_a=cam_forward) if snapshot is not None else None
        if hit is None:
            # no lidar return: the bearing of the camera ray seen from the body centre
            # is the camera bearing to within the (unknown-distance) parallax
            bearing, dist = cam, None
        else:
            bearing, dist = hit["bearing_deg"], hit["distance_m"]
        source = "lidar" if dist is not None else None
        cam_d = None
        if CAMERA_HEIGHT_M is not None and CAMERA_TILT_DEG is not None \
                and y1 < height - 2:                      # bottom edge in frame = floor contact visible
            cam_d = ground_distance((x0 + x1) / 2, y1, width, height, camera,
                                    CAMERA_HEIGHT_M, CAMERA_TILT_DEG, cam_forward)
        if dist is None and cam_d is not None:          # lidar has nothing: fall back to the floor geometry
            bearing, dist, source = cam_d["bearing_deg"], cam_d["distance_m"], "camera"
        out.append({"label": label, "bearing_deg": round(bearing, 1), "distance_m": dist,
                    "distance_source": source,
                    "camera_distance_m": None if cam_d is None else cam_d["distance_m"],
                    "confidence": round(conf, 2), "box": [round(v, 1) for v in (x0, y0, x1, y1)],
                    "camera_bearing_deg": round(cam, 1)})
    out.sort(key=lambda o: (o["distance_m"] is None, o["distance_m"] or 0.0))
    return out


class Vision:
    """Live objects(): latest camera frame + latest lidar window + pose."""

    def __init__(self, robot, ranger, detector=None, camera=None):
        self.robot, self.ranger = robot, ranger
        self.detector = detector or Detector()
        self.camera = camera if camera is not None else CAMERA

    def snapshot_or_none(self):
        from ranging import RangingUnavailable
        try:
            return self.ranger.snapshot()
        except RangingUnavailable:
            return None

    def objects_now(self, frame=None):
        """Blocking (run it in a thread). Detect on `frame` (default: the
        latest) and range each box. Returns (objects, image_width). Without a
        camera calibration it raises FovNotMeasured; RuntimeError if no frame."""
        if self.camera is None:
            raise FovNotMeasured("camera not calibrated yet: run ./run.sh camcal (checkerboard)")
        frame = frame if frame is not None else self.robot.frame
        if frame is None:
            raise RuntimeError("no camera frame")
        img = frame_image(frame)
        snap = self.snapshot_or_none()          # taken with the frame: same pose
        return objects_from(self.detector.detect(img), img.width, img.height, snap, self.camera), img.width

    def labels_only(self, frame):
        """Detections without bearing/distance (camera not calibrated): for the overlay."""
        img = frame_image(frame)
        return [{"label": lab, "confidence": round(c, 2), "distance_m": None, "box": list(b)}
                for lab, c, b in self.detector.detect(img)], img.width


# ─── synthetic check: python vision.py ───────────────────────────────
def _selftest():
    """Geometry only (no YOLO): put fake boxes where known objects are in the
    synthetic room and check bearing + distance against the true geometry."""
    import ranging
    boxes = ranging._synthetic_room()
    room = np.concatenate([ranging._sample(b) for b in boxes.values()]
                          + [ranging._sample((-3, 3, -2.5, 2.5, 0, 0), 0.05)])
    hfov, W, H = 100.0, 640, 360             # TEST pinhole only - the real lens comes from camcal
    camera = Camera.pinhole(hfov)
    dog, yaw_deg = (-2.2, -0.8), -30.0        # table top (-1.6..-1.0, -2.0..-1.4) ahead-right
    yaw = math.radians(yaw_deg)
    win = room[(np.abs(room[:, 0] - dog[0]) < 3.2) & (np.abs(room[:, 1] - dog[1]) < 3.2)]
    snap = ranging.Snapshot(win, 0.05, dog[0], dog[1], yaw)
    cam = (dog[0] + CAMERA_FORWARD_M * math.cos(yaw), dog[1] + CAMERA_FORWARD_M * math.sin(yaw))

    def box_for(px, py, half_deg=4.0):
        """Fake detection box centred on the room point (px, py) as the camera sees it."""
        b = wrap_deg(math.degrees(math.atan2(py - cam[1], px - cam[0])) - yaw_deg)
        f = (W / 2) / math.tan(math.radians(hfov) / 2)
        xc = W / 2 - f * math.tan(math.radians(b))
        xl, xr = (W / 2 - f * math.tan(math.radians(b + s * half_deg)) for s in (1, -1))
        return xc, (xl, 100.0, xr, 200.0)

    ok = True
    print(f"Synthetic room, dog at {dog} heading {yaw_deg:+.0f} deg (+left), camera {CAMERA_FORWARD_M} m ahead, "
          f"TEST hfov {hfov} deg, {W}px frame")
    # the table's nearest edge point seen from the camera, its true bearing/distance from the body centre
    tx = np.linspace(-1.6, -1.0, 61)
    pts = [(x, y) for x in tx for y in np.linspace(-2.0, -1.4, 61) if x in (-1.6, -1.0) or y in (-2.0, -1.4)]
    for name, target in (("table edge", min(pts, key=lambda p: math.dist(p, cam))),
                         ("table far corner", (-1.0, -2.0)), ("open floor", (0.6, -1.55))):
        xc, box = box_for(*target)
        o = objects_from([(name, 0.9, box)], W, H, snap, camera)[0]
        # truth: nearest true obstacle point in the same camera sector, from the body centre
        a, b = ranging._truth(dog, yaw, room)
        ca, cb = a - CAMERA_FORWARD_M, b
        th = np.degrees(np.arctan2(cb, ca))
        half = abs(camera.bearing(box[0], 150, W, H) - camera.bearing(box[2], 150, W, H)) / 2
        half = min(max(half, SECTOR_MIN_DEG), SECTOR_MAX_DEG) / 2 + 0.3
        m = np.abs(wrap_deg(th - o["camera_bearing_deg"])) <= half
        if not m.any():
            good = o["distance_m"] is None
            ok &= good
            print(f"  {name:<17} box centre col {xc:6.1f}  camera bearing {o['camera_bearing_deg']:+6.1f}  ->  "
                  f"distance {o['distance_m']} (true: nothing in lidar range)  {'ok' if good else 'MISMATCH'}")
            continue
        i = np.argmin(np.hypot(ca, cb)[m])
        ta, tb = a[m][i], b[m][i]
        tr, tbear = math.hypot(ta, tb), math.degrees(math.atan2(tb, ta))
        good = (o["distance_m"] is not None and abs(o["distance_m"] - tr) <= 0.05
                and abs(wrap_deg(o["bearing_deg"] - tbear)) <= 2.5)
        ok &= good
        print(f"  {name:<17} box centre col {xc:6.1f}  camera bearing {o['camera_bearing_deg']:+6.1f}  ->  "
              f"bearing {o['bearing_deg']:+6.1f} (true {tbear:+6.1f})  distance {o['distance_m']} "
              f"(true {tr:.3f})  {'ok' if good else 'MISMATCH'}")
    try:
        objects_from([], W, H, snap, None)
        ok = False
    except FovNotMeasured:
        print("  no camera -> FovNotMeasured  ok")
    ok &= _selftest_lens()
    print("ALL OK" if ok else "SOME MISMATCHES")
    return 0 if ok else 1


def _selftest_lens():
    """Calibrated Camera.ray must invert OpenCV's own projection, for both
    lens models, including near the frame edges and at another image size."""
    import cv2
    ok = True
    W, H = 1280, 720
    K = np.array([[560.0, 0, 652.0], [0, 560.0, 355.0], [0, 0, 1]])
    for kind, D in (("standard", np.array([-0.30, 0.09, 0.001, -0.0005, -0.012])),
                    ("fisheye", np.array([0.05, -0.02, 0.004, -0.001]))):
        cam = Camera(kind, (W, H), K, D)
        worst = 0.0
        for deg in (-50, -35, -20, 0, 15, 30, 45):
            for v in (-0.3, 0.0, 0.25):
                d = np.array([[[math.tan(math.radians(deg)), v, 1.0]]])
                if kind == "fisheye":
                    px = cv2.fisheye.projectPoints(d, np.zeros((3, 1)), np.zeros((3, 1)), K, D)[0][0, 0]
                else:
                    px = cv2.projectPoints(d, np.zeros(3), np.zeros(3), K, D)[0][0, 0]
                for scale in (1.0, 0.5):                    # also at the 640 px detection size
                    xn, yn = cam.ray(px[0] * scale, px[1] * scale, W * scale, H * scale)
                    worst = max(worst, abs(math.degrees(math.atan(xn)) - deg), abs(yn - v) * 57.3)
        good = worst < 0.05
        ok &= good
        print(f"  {kind:<8} lens: ray() inverts projection to within {worst:.4f} deg  {'ok' if good else 'MISMATCH'}")
    return ok


if __name__ == "__main__":
    raise SystemExit(_selftest())
