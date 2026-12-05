#!/usr/bin/env python3
"""Rerun visualization: what the dog sees, where it is, and what the agent
decided, on one timeline. Browser viewer (we're on WSL, no native window).

Live:
    ./run.sh agent --viz "goal"      agent decisions + sensors
    ./run.sh record --viz            sensors only, no motion (record.py)
  Both also record the sensors next to the log (feed.Recorder):
    runs/<ts>-<script>.jsonl         decisions / events
    runs/<ts>-<script>.sensors/      poses, imu, cam/<ms>.jpg, lidar/<ms>.npz

Replay:
    ./run.sh viz runs/<ts>-agent.jsonl [--save out.rrd] [--export] [--port 9090]
                                       [--detect N [--hfov DEG]]   (default lens: camcal calibration)
  Rebuilds the same entities from the log (+ the .sensors/ folder if there
  is one), prints the drift readout, and with --export writes the map
  (runs/<ts>-<script>.map/). Runs recorded before --viz existed have no
  camera/lidar; you get the pose track, heading and the reasoning text.

Open the printed http://localhost:<port>/... URL in a Windows browser (WSL
mirrored networking forwards localhost). Scrub the timeline to watch the
map build up.

Entities:
  world/map/<n>       accumulated lidar voxels (odom frame), coloured by height.
                      Each chunk holds only voxels not seen before, logged
                      once, so the viewer stores every point once and
                      scrubbing back shows the map as it was then.
  world/scan          the latest lidar message (subsampled)
  world/dog           Transform3D from rt/utlidar/robot_pose (+ body box, nose arrow)
  world/trail         path so far
  map2d/grid          2D occupancy grid from the voxels (black obstacle, white
                      free floor, grey unknown; north up), mapping.occupancy_grid
  map2d/dog, map2d/trail   the dog and its path drawn on the grid
  camera              forward camera (JPEG)
  camera/objects      YOLO detections + lidar distance ("chair 1.4 m"), vision.py
  agent/log           TextLog: model reasoning, each tool call and its result
  agent/now           TextDocument: the current step's action and reasoning
Timelines: "time" (wall clock) and "step" (agent model call number).

No SLAM: the map is the dog's own voxel map, unioned over the run (see
docs/MAPPING_DECISION.md).
"""
import argparse
import json
import math
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np

import rerun as rr
import rerun.blueprint as rrb

from mapping import (DriftTracker, VoxelMap, export_map, height_rgb, occupancy_grid,
                     quat_yaw, world_to_pixel)

WEB_PORT = 9090
GRPC_PORT = 9876
SCAN_HZ = 2           # latest-scan refresh
SCAN_MAX_POINTS = 4000  # subsample the latest-scan layer: it is the bulk of viewer memory
MAP_HZ = 1.0          # new-voxel chunk flush rate
GRID_HZ = 0.5         # 2D occupancy grid refresh
TRAIL_MIN_M = 0.03    # add a trail point after this much travel
BODY_HALF = (0.35, 0.155, 0.1)   # Go2 body, roughly (m)
CAM_WIDTH = 640       # camera frames are logged this wide (feed.CAM_WIDTH, recorded cam/*.jpg)


def _iso_to_unix(s):
    return datetime.fromisoformat(s).timestamp()


def yaw_to_quat(yaw):
    """Rotation about +z (CCW) as xyzw."""
    return [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]


class Viz:
    """Thin wrapper over one Rerun recording served to the browser viewer.
    Every method takes the wall-clock time `t` (unix seconds) it describes,
    so live and replay produce the same timeline."""

    def __init__(self, name, web_port=WEB_PORT, grpc_port=GRPC_PORT, save_to=None, vmap=None):
        """Serve to the browser viewer, or with save_to write an .rrd instead."""
        rr.init("robodog", recording_id=name)
        if save_to:
            rr.save(save_to, default_blueprint=self.blueprint())
            self.url = None
        else:
            url = rr.serve_grpc(grpc_port=grpc_port, default_blueprint=self.blueprint())
            rr.serve_web_viewer(web_port=web_port, open_browser=False, connect_to=url)
            self.url = f"http://localhost:{web_port}/?url={url}"
        rr.log("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
        rr.log("world/dog/body", rr.Boxes3D(half_sizes=[BODY_HALF], colors=[(230, 120, 40)]), static=True)
        rr.log("world/dog/nose", rr.Arrows3D(origins=[(0, 0, 0)], vectors=[(0.5, 0, 0)],
                                             colors=[(255, 60, 60)]), static=True)
        self.vmap = vmap if vmap is not None else VoxelMap()
        self.pending = []             # new voxel index arrays not yet logged
        self.chunks = 0
        self.z_range = None           # colour scale, fixed from the first big scan
        self.full_warned = False
        self.res = 0.05
        self.trail = []
        self.grid_meta = None
        self._grid_busy = False
        self.last = {"scan": 0.0, "map": 0.0, "grid": 0.0}

    @staticmethod
    def blueprint():
        return rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial3DView(origin="world", name="room (odom frame)"),
                rrb.Vertical(
                    rrb.Spatial2DView(origin="map2d", name="map (2D occupancy)"),
                    rrb.Spatial2DView(origin="camera", name="camera"),
                    row_shares=[1, 1],
                ),
                rrb.Vertical(
                    rrb.TextDocumentView(origin="agent/now", name="now"),
                    rrb.TextLogView(origin="agent/log", name="decisions"),
                    row_shares=[1, 2],
                ),
                column_shares=[3, 2, 2],
            ),
            collapse_panels=True,
        )

    def _t(self, t, step=None):
        rr.set_time("time", timestamp=t)
        if step is not None:
            rr.set_time("step", sequence=step)

    def _due(self, key, t, hz):
        if t - self.last[key] >= 1.0 / hz:
            self.last[key] = t
            return True
        return False

    # ── sensors ─────────────────────────────────────────────────────
    def camera(self, t, jpeg_bytes):
        self._t(t)
        rr.log("camera", rr.EncodedImage(contents=jpeg_bytes, media_type="image/jpeg"))

    def pose(self, t, xyz, quat_xyzw):
        self._t(t)
        rr.log("world/dog", rr.Transform3D(translation=xyz, quaternion=rr.Quaternion(xyzw=quat_xyzw)))
        if not self.trail or math.dist(self.trail[-1], xyz) >= TRAIL_MIN_M:
            self.trail.append(tuple(xyz))
            if len(self.trail) >= 2:
                rr.log("world/trail", rr.LineStrips3D([self.trail], colors=[(255, 200, 0)], radii=[0.01]))
        if self.grid_meta:
            self._dog_on_grid(xyz, quat_xyzw)

    def _dog_on_grid(self, xyz, q):
        m = self.grid_meta
        c, r = world_to_pixel(m, xyz[0], xyz[1])
        yaw = quat_yaw(q)
        nose = 0.4 / m["resolution"]                 # 0.4 m arrow, in pixels
        rr.log("map2d/dog", rr.Arrows2D(origins=[(c, r)], vectors=[(nose * math.cos(yaw), -nose * math.sin(yaw))],
                                        colors=[(255, 60, 60)], radii=[1.0]))

    def lidar(self, t, points, res=None, force=False):
        """points: Nx3 in the odom frame. New voxels go into the shared
        VoxelMap; the latest scan is logged at SCAN_HZ, new voxels flushed as
        one chunk at MAP_HZ and the 2D grid at GRID_HZ (force=True does all
        three now - replay feeds thinned data). Runs on the asyncio loop
        next to the motion loops, so the cost is per scan, never per map."""
        if points is None or len(points) == 0:
            return
        if res:
            self.res = round(float(res), 6)
        pts = np.asarray(points, dtype=np.float32)
        new = self.vmap.add(pts, self.res)
        if new is None:
            if not self.full_warned:
                self.full_warned = True
                self.event(t, f"map full ({len(self.vmap)} voxels): no longer adding", level="WARN")
        elif len(new):
            self.pending.append(new)
        if self.z_range is None and len(pts) >= 1000:
            lo, hi = np.percentile(pts[:, 2], 2), np.percentile(pts[:, 2], 98)
            self.z_range = (float(lo), float(max(hi, lo + 1.0)))
        self._t(t)
        if force or self._due("scan", t, SCAN_HZ):
            shown = pts if len(pts) <= SCAN_MAX_POINTS else pts[::len(pts) // SCAN_MAX_POINTS + 1]
            rr.log("world/scan", rr.Points3D(shown, colors=[(255, 80, 200)], radii=[self.res * 0.35]))
        if self.pending and (force or self._due("map", t, MAP_HZ)):
            m = np.concatenate(self.pending).astype(np.float32) * self.res
            self.pending = []
            rr.log(f"world/map/{self.chunks:05d}",
                   rr.Points3D(m, colors=height_rgb(m[:, 2], self.z_range), radii=[self.res * 0.45]))
            self.chunks += 1
        if force or self._due("grid", t, GRID_HZ):
            self.grid(t, background=not force)

    def grid(self, t, background=False):
        """2D occupancy grid from the whole map: O(map), so live (background=True)
        it runs in a thread on a snapshot of the voxel parts - on the asyncio
        loop it would stall the 10 Hz Move stream and turn_to's control ticks
        on a big map. One at a time; a refresh due while one runs is skipped.
        Replay calls it inline."""
        res = self.vmap.res or self.res
        if not background:
            self._grid_job(t, self.vmap.keys(), res, list(self.trail))
            return
        if self._grid_busy:
            return
        self._grid_busy = True
        parts, trail = list(self.vmap.parts), list(self.trail)

        def job():
            try:
                keys = np.concatenate(parts) if parts else np.empty((0, 3), np.int32)
                self._grid_job(t, keys, res, trail)
            except Exception:
                pass                                    # a viewer refresh must never matter
            finally:
                self._grid_busy = False
        threading.Thread(target=job, daemon=True).start()

    def _grid_job(self, t, keys, res, trail):
        zs = [p[2] for p in trail] or ([self.vmap.body_z] if self.vmap is not None and self.vmap.body_z is not None else [])
        xy = (trail[-1][0], trail[-1][1]) if trail else (self.vmap.body_xy if self.vmap is not None else None)
        img, meta = occupancy_grid(keys, res, body_z=float(np.median(zs)) if zs else None, body_xy=xy)
        if img is None:
            return
        self._t(t)                                      # rerun's time context is per thread
        self.grid_meta = meta
        rr.log("map2d/grid", rr.Image(img))
        if len(trail) >= 2:
            px = [world_to_pixel(meta, x, y) for x, y, _ in trail]
            rr.log("map2d/trail", rr.LineStrips2D([px], colors=[(255, 170, 0)], radii=[0.6]))

    def objects(self, t, objs, width, jpeg=None):
        """Detections drawn on the camera frame: "chair 1.4 m" (green), or
        "chair ?" (grey) when the lidar has no distance. Box coordinates are
        in a frame `width` px wide, scaled to the logged camera width. Pass
        jpeg (the detected frame) to log that exact frame at t as well."""
        self._t(t)
        if jpeg is not None:
            rr.log("camera", rr.EncodedImage(contents=jpeg, media_type="image/jpeg"))
        if not objs:
            rr.log("camera/objects", rr.Clear(recursive=False))
            return
        k = CAM_WIDTH / width
        mins = [(o["box"][0] * k, o["box"][1] * k) for o in objs]
        sizes = [((o["box"][2] - o["box"][0]) * k, (o["box"][3] - o["box"][1]) * k) for o in objs]
        labels = [f"{o['label']} {o['distance_m']:.1f} m" if o.get("distance_m") is not None
                  else f"{o['label']} ?" for o in objs]
        colors = [(60, 230, 90) if o.get("distance_m") is not None else (170, 170, 170) for o in objs]
        rr.log("camera/objects", rr.Boxes2D(mins=mins, sizes=sizes, labels=labels, colors=colors,
                                            show_labels=True))

    # ── agent ───────────────────────────────────────────────────────
    def stop_reason(self, t, reason, points_xy=None, z=0.15, lane=None):
        """Why a guarded motion stopped: the cells that triggered it as big red points
        (odom x, y at height z), the lane it was checking (list of x, y), and the reason."""
        try:
            self._t(t)
            if points_xy is not None and len(points_xy):
                p = [(float(x), float(y), z) for x, y in points_xy]
                rr.log("world/STOP/blockers", rr.Points3D(p, colors=[(255, 0, 0)], radii=[0.05]))
            else:
                rr.log("world/STOP/blockers", rr.Clear(recursive=False))
            if lane is not None:
                rr.log("world/STOP/lane", rr.LineStrips3D([[(float(x), float(y), z) for x, y in lane]],
                                                          colors=[(255, 220, 0)], radii=[0.01]))
            rr.log("agent/log", rr.TextLog(f"STOPPED: {reason}", level="WARN"))
        except Exception:
            pass

    def clear_stop(self, t):
        try:
            self._t(t)
            rr.log("world/STOP", rr.Clear(recursive=True))
        except Exception:
            pass

    def event(self, t, text, step=None, level="INFO"):
        self._t(t, step)
        rr.log("agent/log", rr.TextLog(text, level=level))

    def decision(self, t, step, text, calls, heading=None):
        """One model step: its visible reasoning and the tool calls it made
        (calls: [{tool, input, result}] - result may be None while pending)."""
        self._t(t, step)
        if text:
            rr.log("agent/log", rr.TextLog(f"#{step} thinks: {text}", level="INFO"))
        lines = []
        for c in calls:
            args = json.dumps(c.get("input", {}))
            res = c.get("result")
            lines.append(f"- `{c['tool']}({args})`" + (f" -> {res}" if res is not None else ""))
            rr.log("agent/log", rr.TextLog(f"#{step} {c['tool']}({args})" + (f" -> {res}" if res is not None else ""),
                                          level="DEBUG" if c["tool"] in ("look", "pose") else "WARN"))
        md = (f"### step {step}" + (f" · heading {heading:.0f}°" if heading is not None else "")
              + "\n\n" + (text or "_(no visible reasoning)_") + "\n\n" + "\n".join(lines))
        rr.log("agent/now", rr.TextDocument(md, media_type="text/markdown"))


# ─── replay ─────────────────────────────────────────────────────────
def estimate_yaw0(rows):
    """Old logs have heading (deg clockwise from start) but no absolute yaw.
    During a forward move the travel bearing equals the absolute yaw, so
    yaw0 = bearing + heading (radians, CCW). Circular mean over forward moves
    that covered > 0.2 m; 0 if there are none."""
    s = c = 0.0
    for r in rows:
        if not r.get("pose") or not r.get("pose_after"):
            continue
        if not any(x["tool"] == "move" and x["input"].get("direction") == "forward" for x in r.get("calls", [])):
            continue
        dx, dy = r["pose_after"][0] - r["pose"][0], r["pose_after"][1] - r["pose"][1]
        if math.hypot(dx, dy) < 0.2:
            continue
        a = math.atan2(dy, dx) + math.radians(r["heading_deg"])
        s, c = s + math.sin(a), c + math.cos(a)
    return math.atan2(s, c) if (s or c) else 0.0


def replay(log_path, viz, drift=None, detect_every=0, hfov=None):
    """detect_every N > 0: YOLO on every Nth recorded camera frame, ranged
    against the latest recorded lidar window + pose (vision.objects_from),
    drawn as camera/objects. hfov None -> the camcal calibration (vision.CAMERA),
    and without one, labels without distance."""
    log_path = Path(log_path)
    rows = [json.loads(line) for line in log_path.open() if line.strip()]
    steps = [r for r in rows if "step" in r]
    sensors = log_path.with_suffix(".sensors")
    have_sensors = sensors.is_dir()
    yaw0 = None if have_sensors else estimate_yaw0(steps)

    def yaw_of(r):
        if r.get("yaw_rad") is not None:
            return r["yaw_rad"]
        return yaw0 - math.radians(r.get("heading_deg") or 0)

    def pose(t, xyz, q):
        viz.pose(t, xyz, q)
        if drift:
            drift.update(t, xyz[0], xyz[1], quat_yaw(q))

    for r in rows:
        t = _iso_to_unix(r["t"])
        if r.get("event") == "start":
            viz.event(t, f"START {r.get('goal') or r.get('script', '')}  model {r.get('model')}  "
                         f"avoid {r.get('avoid', 'on (pre-flag log)')}", step=0)
            if not have_sensors and r.get("start_pos"):
                pose(t, [*r["start_pos"][:2], 0.0], yaw_to_quat(yaw0))
        elif r.get("event") == "end":
            viz.event(t, f"END {r.get('why')}", level="WARN")
        elif r.get("event"):
            viz.event(t, f"{r['event']}: {json.dumps({k: v for k, v in r.items() if k not in ('t', 'event')})[:400]}")
        elif "step" in r:
            # the row is written after the tools ran; t_response (newer logs)
            # is when the model answered, which is when the decision happened
            if r.get("t_response"):
                t = _iso_to_unix(r["t_response"])
            viz.decision(t, r["step"], r.get("text", ""), r.get("calls", []), r.get("heading_deg"))
            if not have_sensors:
                for key in ("pose", "pose_after"):
                    if r.get(key):
                        pose(t, [*r[key][:2], 0.0], yaw_to_quat(yaw_of(r)))

    n_cam = n_lidar = n_pose = 0
    det = None
    if detect_every and have_sensors:
        import io
        from PIL import Image
        import ranging
        import vision
        det = vision.Detector().warm()
        last_pts = last_pose = None
        det_stats = {"frames": 0, "objects": 0, "with_distance": 0, "labels": {}, "examples": []}
    if have_sensors:
        # One time-ordered stream, so the dog is drawn on the grid as it was then.
        events = []
        pf = sensors / "poses.jsonl"
        if pf.exists():
            events += [(p["t"], 0, p) for p in map(json.loads, pf.open())]
        events += [(int(f.stem) / 1000, 1, f) for f in (sensors / "lidar").glob("*.npz")]
        events += [(int(f.stem) / 1000, 2, f) for f in (sensors / "cam").glob("*.jpg")]
        events.sort(key=lambda e: (e[0], e[1]))
        for t, kind, x in events:
            if kind == 0:
                pose(x["t"], x["p"], x["q"])
                n_pose += 1
                if det:
                    last_pose = x
            elif kind == 1:
                d = np.load(x)
                res = float(d["res"])
                viz.lidar(t, d["k"].astype(np.float32) * res, res, force=True)
                n_lidar += 1
                if det:
                    last_pts = (d["k"].astype(np.float32) * res, res)
            else:
                jpeg = x.read_bytes()
                viz.camera(t, jpeg)
                n_cam += 1
                if det and n_cam % detect_every == 0:
                    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
                    snap = None
                    if last_pts is not None and last_pose is not None:
                        snap = ranging.Snapshot(last_pts[0], last_pts[1], last_pose["p"][0], last_pose["p"][1],
                                                quat_yaw(last_pose["q"]), body_z=last_pose["p"][2])
                    dets = det.detect(img)
                    cam = vision.Camera.pinhole(hfov) if hfov is not None else vision.CAMERA
                    if cam is not None:
                        objs = vision.objects_from(dets, img.width, img.height, snap, cam)
                    else:
                        objs = [{"label": lab, "confidence": round(c, 2), "distance_m": None, "box": list(b)}
                                for lab, c, b in dets]
                    viz.objects(t, objs, img.width)
                    det_stats["frames"] += 1
                    det_stats["objects"] += len(objs)
                    det_stats["with_distance"] += sum(o["distance_m"] is not None for o in objs)
                    for o in objs:
                        det_stats["labels"][o["label"]] = det_stats["labels"].get(o["label"], 0) + 1
                    if len(det_stats["examples"]) < 3 and objs:
                        det_stats["examples"].append([(o["label"], o.get("bearing_deg"), o["distance_m"],
                                                       o["confidence"]) for o in objs])
    return {"steps": len(steps), "poses": n_pose, "frames": n_cam, "scans": n_lidar,
            "voxels": len(viz.vmap),
            "sensors": str(sensors) if have_sensors else None,
            "yaw0_deg": None if yaw0 is None else round(math.degrees(yaw0), 1),
            **({"detect": det_stats} if det else {})}


def main():
    p = argparse.ArgumentParser(description="Replay a runs/*.jsonl in the Rerun web viewer.")
    p.add_argument("log", help="runs/<ts>-agent.jsonl or runs/<ts>-record.jsonl")
    p.add_argument("--port", type=int, default=WEB_PORT, help="web viewer port")
    p.add_argument("--grpc-port", type=int, default=GRPC_PORT)
    p.add_argument("--save", help="write the replay to this .rrd file instead of serving it")
    p.add_argument("--export", action="store_true",
                   help="also write the map (cloud.ply, grid.png, map.json) to runs/<ts>-<script>.map/")
    p.add_argument("--detect", type=int, default=0, metavar="N",
                   help="YOLO + lidar distance overlay on every Nth recorded camera frame")
    p.add_argument("--hfov", type=float, default=None,
                   help="pinhole HFOV for --detect, for testing (default: the camcal calibration; none -> labels only)")
    a = p.parse_args()
    viz = Viz(Path(a.log).stem, web_port=a.port, grpc_port=a.grpc_port, save_to=a.save)
    drift = DriftTracker()
    stats = replay(a.log, viz, drift, detect_every=a.detect, hfov=a.hfov)
    print(f"Replayed {a.log}: {stats}")
    print(drift.banner())
    if a.export:
        print(export_map(Path(a.log).with_suffix(".map"), viz.vmap, drift, source=f"replay of {a.log}"))
    if a.save:
        rr.disconnect()                              # flush the file
        print(f"Saved {a.save}  (drag it into any Rerun viewer)")
        return 0
    print(f"Viewer: {viz.url}\nCtrl+C to stop serving.")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
