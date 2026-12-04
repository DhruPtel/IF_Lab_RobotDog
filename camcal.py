#!/usr/bin/env python3
"""Camera calibration with a checkerboard: focal length AND lens distortion.
Read-only: sends no motion, stand or StopMove. The dog can lie or stand.

  ./run.sh camcal                       live: capture views, calibrate at ESC
  ./run.sh camcal --make-board          write docs/checkerboard_9x6.png and exit
  ./run.sh camcal --from runs/<ts>-camcal   recalibrate from saved frames (no dog)

Why not ./run.sh fov: turning the dog also slides the camera sideways (it is
~0.3 m ahead of the turning axis), and in a room that parallax biased the
FOV ~20% low; the lens is also barrel-distorted, which one FOV number can't
describe. A checkerboard calibration has neither problem.

Board: 10 x 7 squares = 9 x 6 inner corners (docs/checkerboard_9x6.png).
Print it flat, or show it full-screen on a monitor/tablet/phone. Square
size doesn't matter (intrinsics only).

Live: open the printed http://localhost:9090/... URL. Hold the board in
front of the camera; green dots = corners found. SPACE captures a view
(only if the whole board is found). Get 15-25 views that:
  - cover the whole frame, ESPECIALLY the left/right edges and corners
    (that's where the distortion is); the coverage map printed after each
    capture shows what's missing
  - tilt the board in different directions (up to ~45 deg)
  - vary the distance (board filling 1/4 to 1/2 of the frame)
Hold still at capture: motion blur ruins corners. ESC = calibrate + save.

Output: models/camera_calib.json (vision.py loads it: objects() and the
camera-only distance then use the true lens model), RMS reprojection
error (< 0.5 px good, > 1 px redo), the true HFOV and a column -> bearing
table. Frames: runs/<ts>-camcal/ for --from.
"""
import argparse
import asyncio
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

PATTERN = (9, 6)                     # inner corners
ROOT = Path(__file__).resolve().parent
BOARD_PNG = ROOT / "docs" / "checkerboard_9x6.png"
CALIB_PATH = ROOT / "models" / "camera_calib.json"
PREVIEW_HZ = 3
PREVIEW_WIDTH = 640
MIN_VIEWS = 10
SAME_VIEW_PX = 25                    # mean corner move below this = same view, skipped
WEB_PORT, GRPC_PORT = 9090, 9876


def say(line):
    sys.stdout.write(f"\r\033[K{time.strftime('%H:%M:%S')}  {line}\n")
    sys.stdout.flush()


def make_board(path=BOARD_PNG, square=120):
    from PIL import Image
    cols, rows = PATTERN[0] + 1, PATTERN[1] + 1
    m = square
    img = np.full((rows * square + 2 * m, cols * square + 2 * m), 255, np.uint8)
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 0:
                img[m + r * square:m + (r + 1) * square, m + c * square:m + (c + 1) * square] = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)
    return path


def find_corners(gray, accurate=True):
    """9x6 inner corners (N x 2 float32) or None."""
    import cv2
    if accurate:
        ok, c = cv2.findChessboardCornersSB(gray, PATTERN, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    else:
        ok, c = cv2.findChessboardCorners(gray, PATTERN, flags=cv2.CALIB_CB_ADAPTIVE_THRESH
                                          | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK)
    return c.reshape(-1, 2).astype(np.float32) if ok else None


def coverage(views, size, n=3):
    """n x n grid: how many captured corners fell in each cell."""
    w, h = size
    g = np.zeros((n, n), int)
    for c in views:
        cx = np.clip((c[:, 0] / w * n).astype(int), 0, n - 1)
        cy = np.clip((c[:, 1] / h * n).astype(int), 0, n - 1)
        np.add.at(g, (cy, cx), 1)
    return g


def coverage_text(g):
    names = [["top-left", "top", "top-right"], ["left", "centre", "right"],
             ["bottom-left", "bottom", "bottom-right"]]
    rows = ["  " + " ".join("#" if v >= 30 else ("+" if v else ".") for v in r) for r in g]
    missing = [names[i][j] for i in range(3) for j in range(3) if g[i, j] < 30]
    return "\n".join(rows) + ("\n  still thin: " + ", ".join(missing) if missing else "\n  all regions covered")


def calibrate(corner_sets, size):
    """Standard (k1 k2 p1 p2 k3) and fisheye models; returns the better one
    as a dict, plus both RMS values."""
    import cv2
    objp = np.zeros((PATTERN[0] * PATTERN[1], 3), np.float64)
    objp[:, :2] = np.mgrid[0:PATTERN[0], 0:PATTERN[1]].T.reshape(-1, 2)
    obj = [objp.astype(np.float32) for _ in corner_sets]
    img = [c.reshape(-1, 1, 2).astype(np.float32) for c in corner_sets]
    out = {}
    rms, K, D, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    out["standard"] = {"rms": float(rms), "K": K.tolist(), "D": D.ravel().tolist()}
    try:
        Kf, Df = np.zeros((3, 3)), np.zeros((4, 1))
        rms_f, Kf, Df, _, _ = cv2.fisheye.calibrate(
            [o.reshape(1, -1, 3).astype(np.float64) for o in obj],      # OpenCV 5: (1, N, 3) / (1, N, 2)
            [i.reshape(1, -1, 2).astype(np.float64) for i in img],
            size, Kf, Df, flags=getattr(cv2.fisheye, "CALIB_RECOMPUTE_EXTRINSIC", cv2.CALIB_RECOMPUTE_EXTRINSIC)
            | getattr(cv2.fisheye, "CALIB_FIX_SKEW", cv2.CALIB_FIX_SKEW),      # OpenCV 5 moved these to cv2.*
            criteria=(cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-7))
        out["fisheye"] = {"rms": float(rms_f), "K": Kf.tolist(), "D": Df.ravel().tolist()}
    except cv2.error as e:
        out["fisheye"] = {"rms": None, "error": str(e).splitlines()[-1][:200]}
    best = min((m for m in out if out[m].get("rms") is not None), key=lambda m: out[m]["rms"])
    return best, out


def result(corner_sets, size, source):
    """Calibrate, print, save models/camera_calib.json. Returns the dict."""
    import vision
    best, models = calibrate(corner_sets, size)
    m = models[best]
    cal = {"model": best, "size": list(size), "K": m["K"], "D": m["D"], "rms_px": round(m["rms"], 3),
           "views": len(corner_sets), "pattern": list(PATTERN), "created": datetime.now().isoformat(timespec="seconds"),
           "source": str(source),
           "rms_by_model": {k: (None if v.get("rms") is None else round(v["rms"], 3)) for k, v in models.items()}}
    cam = vision.Camera.from_dict(cal)
    w, h = size
    cal["hfov_deg"] = round(cam.bearing(0, h / 2, w, h) - cam.bearing(w, h / 2, w, h), 1)
    cal["bearing_by_column_pct"] = {str(p): round(-cam.bearing(w * p / 100, h / 2, w, h), 1)
                                    for p in range(0, 101, 10)}             # + = right, for reading
    CALIB_PATH.parent.mkdir(parents=True, exist_ok=True)
    CALIB_PATH.write_text(json.dumps(cal, indent=2))
    print(f"\nCALIBRATION  {len(corner_sets)} views, {w}x{h}")
    for k, v in models.items():
        print(f"  {k:<9} rms {('%.3f px' % v['rms']) if v.get('rms') is not None else 'failed: ' + v.get('error', '')}")
    verdict = "good" if m["rms"] < 0.5 else ("usable" if m["rms"] < 1.0 else "POOR - redo with sharper, better-spread views")
    print(f"  -> {best} model, rms {m['rms']:.3f} px ({verdict})")
    K = np.array(m["K"])
    print(f"  fx {K[0, 0]:.1f}  fy {K[1, 1]:.1f}  cx {K[0, 2]:.1f}  cy {K[1, 2]:.1f}  D {np.round(m['D'], 4).tolist()}")
    print(f"  true HFOV {cal['hfov_deg']} deg (centre-pinhole equivalent "
          f"{2 * math.degrees(math.atan(w / 2 / K[0, 0])):.1f} deg)")
    print("  bearing by column (deg, + = right): " +
          "  ".join(f"{p}%:{b:+.1f}" for p, b in cal["bearing_by_column_pct"].items()))
    print(f"  saved {CALIB_PATH}  (vision.py loads it on import)")
    return cal


def from_folder(folder):
    from PIL import Image
    sets, size = [], None
    for f in sorted(Path(folder).glob("view*.png")):
        g = np.asarray(Image.open(f).convert("L"))
        size = (g.shape[1], g.shape[0])
        c = find_corners(g)
        print(f"  {f.name}: {'ok' if c is not None else 'board NOT found'}")
        if c is not None:
            sets.append(c)
    if len(sets) < MIN_VIEWS:
        print(f"only {len(sets)} usable views (need {MIN_VIEWS})")
        return 1
    print(coverage_text(coverage(sets, size)))
    result(sets, size, folder)
    return 0


class CamCal:
    def __init__(self):
        from robot import Robot
        self.quit = asyncio.Event()
        self.robot = Robot(self.quit)
        self.keys = asyncio.Queue()
        self.views = []
        self.size = None
        self.dir = Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-camcal")
        self.dir.mkdir(parents=True, exist_ok=True)

    def on_stdin(self):
        from robot import read_keys
        for k in read_keys():
            if k in ("ESC", "CTRL_C", "EOF"):
                self.quit.set()
            else:
                self.keys.put_nowait(k)

    def viewer(self):
        import rerun as rr
        import rerun.blueprint as rrb
        rr.init("robodog-camcal")
        bp = rrb.Blueprint(rrb.Spatial2DView(origin="camera", name="camera - green = board corners found"))
        url = rr.serve_grpc(grpc_port=GRPC_PORT, default_blueprint=bp)
        rr.serve_web_viewer(web_port=WEB_PORT, open_browser=False, connect_to=url)
        return rr, f"http://localhost:{WEB_PORT}/?url={url}"

    async def preview(self, rr):
        """Live frame + fast corner check at PREVIEW_HZ (downscaled)."""
        from feed import frame_to_jpeg
        while True:
            await asyncio.sleep(1.0 / PREVIEW_HZ)
            f = self.robot.frame
            if f is None:
                continue
            img = f.to_image().convert("L")
            s = PREVIEW_WIDTH / img.width
            small = np.asarray(img.resize((PREVIEW_WIDTH, round(img.height * s))))
            c = await asyncio.to_thread(find_corners, small, False)
            jpeg = await asyncio.to_thread(frame_to_jpeg, f, PREVIEW_WIDTH)
            rr.set_time("time", timestamp=time.time())
            rr.log("camera", rr.EncodedImage(contents=jpeg, media_type="image/jpeg"))
            if c is None:
                rr.log("camera/corners", rr.Clear(recursive=False))
            else:
                rr.log("camera/corners", rr.Points2D(c, colors=[(60, 230, 90)], radii=[3.0]))

    async def capture(self):
        f = self.robot.frame
        if f is None:
            say("no frame")
            return
        img = f.to_image()
        g = np.asarray(img.convert("L"))
        c = await asyncio.to_thread(find_corners, g, True)
        if c is None:
            say("board not found in this frame - whole board visible, sharp, not glaring? try again")
            return
        self.size = (g.shape[1], g.shape[0])
        if self.views and min(np.abs(v - c).mean() for v in self.views) < SAME_VIEW_PX:
            say("almost the same as an earlier view - move or tilt the board first")
            return
        self.views.append(c)
        img.save(self.dir / f"view{len(self.views):02d}.png")
        say(f"view {len(self.views)} captured" + ("" if len(self.views) >= MIN_VIEWS else f" (need >= {MIN_VIEWS})"))
        print(coverage_text(coverage(self.views, self.size)), flush=True)

    async def run(self):
        from robot import ConnectFailed, QuitRequested
        rr, url = self.viewer()
        say(f"VIEWER  open {url}")
        try:
            await self.robot.connect()
        except QuitRequested:
            return 1
        except ConnectFailed as e:
            print(e)
            return 1
        self.robot.conn.video.switchVideoChannel(True)
        prev = asyncio.ensure_future(self.preview(rr))
        say("READY  hold the board up; SPACE = capture a view, ESC = calibrate (no motion is sent)")
        try:
            while True:
                get = asyncio.ensure_future(self.keys.get())
                stop = asyncio.ensure_future(self.quit.wait())
                await asyncio.wait({get, stop}, return_when=asyncio.FIRST_COMPLETED)
                stop.cancel()
                if self.quit.is_set():
                    get.cancel()
                    break
                if get.result() == " ":
                    await self.capture()
        finally:
            prev.cancel()
        return 0

    def finish(self):
        if len(self.views) < MIN_VIEWS:
            print(f"\n{len(self.views)} views - need >= {MIN_VIEWS} to calibrate. Frames: {self.dir}/")
            return
        result(self.views, self.size, self.dir)
        print(f"frames: {self.dir}/  (recalibrate later: ./run.sh camcal --from {self.dir})")


async def amain():
    from robot import install_quit_handlers
    c = CamCal()
    loop = asyncio.get_running_loop()
    install_quit_handlers(loop, c.quit)
    loop.add_reader(sys.stdin.fileno(), c.on_stdin)
    try:
        return await c.run()
    finally:
        loop.remove_reader(sys.stdin.fileno())
        await c.robot.close()              # read-only teardown: no StopMove
        c.finish()


def main():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--make-board", action="store_true")
    p.add_argument("--from", dest="folder")
    a, _ = p.parse_known_args()
    if a.make_board:
        print(f"wrote {make_board()}  - print it flat (or show it full-screen); 9x6 inner corners")
        return 0
    if a.folder:
        return from_folder(a.folder)
    from robot import run_app
    run_app(amain)


if __name__ == "__main__":
    sys.exit(main())
