#!/usr/bin/env python3
"""Door test: scan the room, say what's in it and where, find the door with
the lidar, and (after you confirm) go through it. No LLM: every step is
scripted, printed and logged.

  ./run.sh doortest              scan + report + ask before moving
  ./run.sh doortest --scan-only  scan + report, never walks

  1. SCAN     stand, turn in place 8 x 45 deg. At each stop: camera objects
              (YOLO; bearing via the camcal lens model, else an approximate
              HFOV_GUESS_DEG pinhole) and the lidar window into one map.
  2. REPORT   lidar obstacles (connected blobs in the 2D grid; >= WALL_MIN_M
              long = wall), each with its camera label if one lands on it;
              camera objects with lidar distance; the dog's position.
  3. DOORS    sweep gap() every 3 deg on the accumulated lidar map from where
              he stands: openings DOOR_MIN_M..DOOR_MAX_M wide within
              MAX_DOOR_DIST_M. "door" = both jambs continue as wall away from
              the opening; "gap" = an opening between other things.
  4. CONFIRM  Enter = go through #1, 2-9 = pick another, ESC = stop. Nothing
              walks before this.
  5. GO       if the opening is over APPROACH_IF_M away: turn toward a point
              STAGE_M in front of it and walk there (stops if the lidar sees
              less than APPROACH_STOP_M clear ahead). Then gap_pass: square up,
              centre, creep through, stop when clear.

Logs: runs/<ts>-doortest.jsonl (scan, objects, obstacles, doors, pass result
with trace), runs/<ts>-doortest.sensors/ (replay; ./run.sh slam works on it),
runs/<ts>-doortest.map/ (map export). Avoidance OFF unless --avoid.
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

from feed import LiveFeed, Recorder
from gap_pass import GapPass
from mapping import OCCUPIED, DriftTracker, VoxelMap, export_map, occupancy_grid, quat_yaw
from nav import Nav, TelemetryLost, loud_telemetry, wrap180
from ranging import BODY_LENGTH_M, RangingUnavailable, Snapshot
from robot import ConnectFailed, QuitRequested, Robot, avoid_requested, install_quit_handlers, read_keys, run_app
from vision import CAMERA, Vision

# ─── Configuration ───────────────────────────────────────────────────
SCAN_STEPS = 8                 # stops in the 360 deg scan
SCAN_SETTLE_S = 1.2            # after each turn, before detecting (fresh frame + lidar window)
HFOV_GUESS_DEG = 120.0         # bearing model when the camera isn't calibrated (APPROXIMATE)
SAME_OBJECT_M = 0.6            # sightings of one label this close = one object
LABEL_TO_BLOB_M = 0.6          # a camera object labels the lidar blob this close
WALL_MIN_M = 1.5               # blob at least this long = wall
BLOB_JOIN_CELLS = 2            # dilate the obstacle grid this much before grouping (chair legs)
DOOR_MIN_M, DOOR_MAX_M = 0.55, 4.0   # 12-04: the lab doorway is ~1.6 m; 1.4 rejected it. Wide openings
                                     # (double doors, hall entrances) up to 4 m
DOOR_MIN_DIST_M = 0.7         # openings closer than this are clutter around him, not a door ahead
MAX_DOOR_DIST_M = 4.5
DOOR_SWEEP_DEG = 3
WALL_PROBE_M = 0.5             # a jamb is "wall" if cells continue this far beyond it
APPROACH_IF_M = 2.2            # pass_gap handles up to 2.5 m; walk closer first above this
STAGE_M = 1.3                  # stand this far in front of the opening before pass_gap
APPROACH_SPEED = 0.25
APPROACH_STOP_M = 0.35
SHOW_GAPS = 3                  # non-door gaps listed after the doors
# ─────────────────────────────────────────────────────────────────────


def say(line):
    sys.stdout.write(f"\r\033[K{time.strftime('%H:%M:%S')}  {line}\n")
    sys.stdout.flush()


# ── geometry (pure, testable) ────────────────────────────────────────
def obstacles(vmap):
    """Lidar blobs from the 2D grid: [{kind, centre_xy, size_m, cells}], odom frame."""
    import cv2                                   # comes with ultralytics (the venv's SciPy is unusable)
    img, meta = occupancy_grid(vmap.keys(), vmap.res, body_z=vmap.body_z, body_xy=vmap.body_xy)
    if img is None:
        return []
    occ = img == OCCUPIED
    k = 2 * BLOB_JOIN_CELLS + 1
    grown = cv2.dilate(occ.astype(np.uint8), np.ones((k, k), np.uint8))
    n, lab = cv2.connectedComponents(grown, connectivity=8)
    n -= 1
    res, (ox, oy), h = meta["resolution"], meta["origin_xy"], meta["height"]
    out = []
    for i in range(1, n + 1):
        rows, cols = np.nonzero((lab == i) & occ)
        if len(rows) < 3:
            continue
        xs = ox + (cols + 0.5) * res
        ys = oy + (h - 1 - rows + 0.5) * res
        size = math.hypot(xs.max() - xs.min(), ys.max() - ys.min()) + res
        out.append({"kind": "wall" if size >= WALL_MIN_M else "object",
                    "centre_xy": [round(float(xs.mean()), 2), round(float(ys.mean()), 2)],
                    "size_m": round(size, 2), "cells": int(len(rows)),
                    "_xy": np.stack([xs, ys], 1)})
    return out


def _wall_beyond(J, away, cells_xy, res):
    """Fraction of probe points beyond jamb J (direction `away`) that hit a cell."""
    hits, n = 0, 0
    for s in np.arange(res * 2, WALL_PROBE_M + 1e-9, res * 2):
        p = J + away * s
        n += 1
        hits += bool((np.hypot(cells_xy[:, 0] - p[0], cells_xy[:, 1] - p[1]) <= res * 1.6).any())
    return hits / max(n, 1)


def _blob_kind(J, blobs):
    best = None
    for b in blobs:
        d = float(np.hypot(b["_xy"][:, 0] - J[0], b["_xy"][:, 1] - J[1]).min())
        if best is None or d < best[0]:
            best = (d, b["kind"])
    return best[1] if best and best[0] <= 0.12 else None


def find_doors(points, res, x, y, yaw, blobs=None, body_z=None):
    """Openings around (x, y) in the accumulated lidar map. Returns a list of
    {kind, width_m, centre_xy, distance_m, bearing_deg (+ = RIGHT), skew_deg, walls}
    nearest door first. kind "door" = both jambs are on wall-sized lidar blobs
    (obstacles(); skipped if blobs is None) AND the wall continues beyond each
    jamb; anything else is a "gap"."""
    snap = Snapshot(points, res, x, y, yaw, body_z=body_z)
    cx, cy = snap.to_odom(snap.a, snap.b)
    cells = np.stack([cx, cy], 1)
    P = np.array([x, y])
    found = []
    for b in range(-180, 180, DOOR_SWEEP_DEG):
        g = snap.gap(b)
        if g["width_m"] is None:
            continue
        L, R = np.array(snap.to_odom(*g["left_ab"])), np.array(snap.to_odom(*g["right_ab"]))
        w = float(np.hypot(*(L - R))) - res
        C = (L + R) / 2
        dist = float(np.hypot(*(C - P)))
        if not (DOOR_MIN_M <= w <= DOOR_MAX_M) or not (DOOR_MIN_DIST_M <= dist <= MAX_DOOR_DIST_M):
            continue
        if any(np.hypot(*(C - np.array(f["centre_xy"]))) < 0.3 for f in found):
            continue
        u = (L - R) / np.hypot(*(L - R))
        walls = (_wall_beyond(L, u, cells, res), _wall_beyond(R, -u, cells, res))
        n = np.array([u[1], -u[0]])
        if n @ (C - P) < 0:
            n = -n
        to_c = math.atan2(C[1] - y, C[0] - x)
        on_wall = blobs is None or (_blob_kind(L, blobs) == "wall" and _blob_kind(R, blobs) == "wall")
        found.append({
            "kind": "door" if min(walls) >= 0.6 and on_wall else "gap",
            "width_m": round(w, 2), "centre_xy": [round(float(C[0]), 2), round(float(C[1]), 2)],
            "distance_m": round(dist, 2),
            "bearing_deg": round(-wrap180(math.degrees(to_c - yaw)), 1),
            "skew_deg": round(abs(wrap180(math.degrees(math.atan2(n[1], n[0]) - to_c))), 1),
            "walls": [round(v, 2) for v in walls], "_n": n.tolist(), "_L": L.tolist(), "_R": R.tolist()})
    found.sort(key=lambda f: (f["kind"] != "door", f["distance_m"]))
    return found


def merge_sightings(sightings):
    """[{label, xy, confidence, ...}] -> one entry per object (same label within SAME_OBJECT_M)."""
    objs = []
    for s in sorted(sightings, key=lambda s: -s["confidence"]):
        for o in objs:
            if o["label"] == s["label"] and s["xy"] is not None and o["xy"] is not None and \
                    math.hypot(o["xy"][0] - s["xy"][0], o["xy"][1] - s["xy"][1]) < SAME_OBJECT_M:
                o["seen"] += 1
                break
        else:
            objs.append({**s, "seen": 1})
    return objs


# ── the run ──────────────────────────────────────────────────────────
class DoorTest:
    def __init__(self, scan_only=False, go=False, viz=False, hold_s=0):
        self.scan_only, self.auto_go, self.hold_s = scan_only, go, hold_s
        self.quit = asyncio.Event()
        self.keys = asyncio.Queue()
        self.robot = Robot(self.quit)
        self.nav = Nav(self.robot, self.quit)
        from ranging import Ranger
        self.ranger = Ranger(self.nav)
        self.vision = Vision(self.robot, self.ranger)
        self.vmap = VoxelMap()
        self.drift = DriftTracker()
        Path("runs").mkdir(exist_ok=True)
        self.log_path = Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-doortest.jsonl")
        self.feed = None
        self.viz = None
        if viz:
            import viz as vizmod
            self.viz = vizmod.Viz(self.log_path.stem, vmap=self.vmap)
            say(f"VIZ  open {self.viz.url}")

    def on_stdin(self):
        for k in read_keys():
            if k in ("ESC", "CTRL_C", "EOF"):
                self.quit.set()
                return
            self.keys.put_nowait(k)

    def log(self, **row):
        with self.log_path.open("a") as f:
            f.write(json.dumps({"t": datetime.now().isoformat(timespec="milliseconds"), **row}, default=str) + "\n")

    def pose(self):
        (x, y, _), q = self.nav.pose3()
        return x, y, quat_yaw(q)

    async def detect(self):
        """Camera objects at this stop, placed in the odom frame."""
        f = self.robot.frame
        if f is None:
            return []
        x, y, yaw = self.pose()
        out = []
        if CAMERA is not None:
            objs, _ = await asyncio.to_thread(self.vision.objects_now, f)
            for o in objs:
                out.append({"label": o["label"], "confidence": o["confidence"], "bearing_left_deg": o["bearing_deg"],
                            "distance_m": o["distance_m"], "approx_bearing": False})
        else:
            labs, w = await asyncio.to_thread(self.vision.labels_only, f)
            try:
                snap = self.ranger.snapshot()
            except RangingUnavailable:
                snap = None
            for o in labs:
                cxp = (o["box"][0] + o["box"][2]) / 2
                b = (0.5 - cxp / w) * HFOV_GUESS_DEG                     # + = left, rough
                hit = snap.hit(b, 10) if snap else None
                out.append({"label": o["label"], "confidence": o["confidence"], "bearing_left_deg": round(b, 1),
                            "distance_m": hit["distance_m"] if hit else None, "approx_bearing": True})
        for o in out:
            d = o["distance_m"]
            o["xy"] = None if d is None else [round(x + d * math.cos(yaw + math.radians(o["bearing_left_deg"])), 2),
                                              round(y + d * math.sin(yaw + math.radians(o["bearing_left_deg"])), 2)]
        return out

    async def scan(self):
        sightings = []
        step = 360 / SCAN_STEPS
        for i in range(SCAN_STEPS):
            if i:
                await self.nav.turn_by(step)
            await self.nav.pause(SCAN_SETTLE_S)
            seen = await self.detect()
            sightings += seen
            say(f"SCAN  {i + 1}/{SCAN_STEPS} heading {self.nav.heading():5.1f}: "
                + (", ".join(f"{o['label']} {o['distance_m']}m" for o in seen) or "nothing recognised"))
        return merge_sightings(sightings)

    def report(self, objs):
        x, y, yaw = self.pose()
        blobs = obstacles(self.vmap)
        for o in objs:                                     # label the lidar blobs
            if o["xy"] is None:
                continue
            near = [(math.hypot(b["centre_xy"][0] - o["xy"][0], b["centre_xy"][1] - o["xy"][1]), b)
                    for b in blobs if b["kind"] == "object"]
            near = [nb for nb in near if nb[0] <= LABEL_TO_BLOB_M]
            if near:
                min(near, key=lambda nb: nb[0])[1].setdefault("labels", set()).add(o["label"])

        def rel(xy):
            d = math.hypot(xy[0] - x, xy[1] - y)
            b = -wrap180(math.degrees(math.atan2(xy[1] - y, xy[0] - x) - yaw))
            return f"{d:4.2f} m at {abs(b):3.0f} deg {'right' if b > 0 else 'left '}"
        say(f"WHERE  dog at odom ({x:+.2f}, {y:+.2f}), heading {self.nav.heading():.0f} deg "
            f"(clockwise from where he started)")
        walls = [b for b in blobs if b["kind"] == "wall"]
        things = sorted((b for b in blobs if b["kind"] == "object"),
                        key=lambda b: math.hypot(b["centre_xy"][0] - x, b["centre_xy"][1] - y))
        say(f"LIDAR  {len(walls)} wall segment(s), {len(things)} obstacle(s):")
        for b in things:
            lab = ", ".join(sorted(b.get("labels", []))) or "?"
            say(f"         {lab:<16} {rel(b['centre_xy'])}   ~{b['size_m']:.2f} m across")
        approx = " (bearings APPROXIMATE: camera not calibrated, run ./run.sh camcal)" if CAMERA is None else ""
        say(f"CAMERA {len(objs)} object(s){approx}:")
        for o in objs:
            where = rel(o["xy"]) if o["xy"] else "no lidar distance"
            say(f"         {o['label']:<16} {where}   conf {o['confidence']:.2f}, seen {o['seen']}x")
        found = find_doors(self.vmap.points().astype(np.float64), self.vmap.res, x, y, yaw, blobs,
                           body_z=self.nav.pose3()[0][2])
        real = [d for d in found if d["kind"] == "door"]
        doors = real + [d for d in found if d["kind"] != "door"][:SHOW_GAPS]
        say(f"DOORS  {len(real)} door(s), {len(found) - len(real)} other gap(s) {DOOR_MIN_M}-{DOOR_MAX_M} m wide "
            f"(showing {min(SHOW_GAPS, len(found) - len(real))}):")
        if not real:
            say("       NO DOOR FOUND. The lidar map only reaches ~3 m from where he stands: put him within "
                "2-3 m of the door, facing it, and run again.")
        for i, d in enumerate(doors, 1):
            side = "right" if d["bearing_deg"] > 0 else "left"
            say(f"    #{i}  {d['kind']:<4}  {d['width_m']:.2f} m wide, {d['distance_m']:.2f} m away at "
                f"{abs(d['bearing_deg']):.0f} deg {side}, approach skew {d['skew_deg']:.0f} deg")
        self.log(event="report", pose=[x, y, math.degrees(yaw)],
                 obstacles=[{k: (sorted(v) if isinstance(v, set) else v) for k, v in b.items() if k != "_xy"} for b in blobs],
                 objects=objs, doors=[{k: v for k, v in d.items() if not k.startswith("_")} for d in doors])
        return doors

    async def choose(self, doors):
        first = "the door #1" if doors[0]["kind"] == "door" else "#1 (a GAP, not a door)"
        say(f"CONFIRM  Enter = go through {first}, 2-9 = another, ESC = stop.  Clear the way, remote in hand.")
        while True:
            k = await self.robot.until_quit(self.keys.get(), None)
            if k in ("\n", "\r"):
                return doors[0]
            if k.isdigit() and 1 <= int(k) <= len(doors):
                return doors[int(k) - 1]

    async def approach(self, door):
        """Walk to STAGE_M in front of the opening if it's too far for gap_pass."""
        x, y, yaw = self.pose()
        C, n = np.array(door["centre_xy"]), np.array(door["_n"])
        s_now = float((np.array([x, y]) - C) @ n)          # negative = in front of it
        if -s_now <= APPROACH_IF_M:
            return
        S = C - n * STAGE_M
        dist = float(np.hypot(*(S - [x, y])))
        turn = -wrap180(math.degrees(math.atan2(S[1] - y, S[0] - x) - yaw))
        say(f"APPROACH  {dist:.2f} m to a spot {STAGE_M} m in front of it (turn {turn:+.0f} deg)")
        await self.nav.turn_by(turn)
        start = np.array(self.pose()[:2])
        tick = 1.0 / self.robot.rate_hz()
        t_end = time.monotonic() + dist / APPROACH_SPEED * 1.5
        while time.monotonic() < t_end:
            await self.nav.pause(tick)
            if np.hypot(*(np.array(self.pose()[:2]) - start)) >= dist:
                break
            c = self.ranger.snapshot().clearance(0)
            if c is not None and c < APPROACH_STOP_M:
                say(f"APPROACH  stopped: {c:.2f} m clear ahead")
                break
            self.robot.drive(APPROACH_SPEED, 0, 0)
        self.robot.drive(0, 0, 0)
        await self.nav.pause(0.8)

    async def go(self, door):
        await self.approach(door)
        x, y, yaw = self.pose()
        C = door["centre_xy"]
        bearing = -wrap180(math.degrees(math.atan2(C[1] - y, C[0] - x) - yaw))   # + = right
        r = await GapPass(self.nav, self.ranger, self.robot).run(bearing, progress=say)
        self.log(event="pass_gap", door={k: v for k, v in door.items() if not k.startswith("_")}, **r)
        say(f"RESULT  {r['result'].upper()}: {r['reason']}")
        if self.viz:
            self.viz.event(time.time(), f"pass_gap {r['result']}: {r['reason']}")
        if r.get("min_side_clearance_m") is not None:
            say(f"        closest side clearance {r['min_side_clearance_m']:.3f} m, "
                f"opening {r.get('width_m')} m, start offset {r.get('start_offset_m')} m")
        return r

    async def run(self):
        try:
            await self.robot.connect()
        except QuitRequested:
            return 1
        except ConnectFailed as e:
            print(e)
            return 1
        try:
            say(await self.robot.apply_avoid(avoid_requested()))
            code = await self.robot.sport('BalanceStand')
            say(f"BalanceStand -> code {code}")
            if code != 0:
                say("ABORT  the dog refused to stand (motor fault?) - power-cycle him; nothing will move")
                return 1
            say(await self.nav.start(video=True))
            if not (self.nav.imu_ok() and self.nav.camera_ok()):
                say("ABORT  needs IMU and camera")
                return 1
            rec = Recorder(self.log_path.with_suffix(".sensors"))
            self.feed = LiveFeed(self.robot, self.nav, viz=self.viz, recorder=rec, vmap=self.vmap,
                                 drift=self.drift, ranger=self.ranger, vision=self.vision if self.viz else None)
            self.feed.start(lidar=True)
            say("YOLO loading...")
            await asyncio.to_thread(self.vision.detector.warm)
            for _ in range(50):
                if self.ranger.msgs:
                    break
                await self.nav.pause(0.1)
            if not self.ranger.msgs:
                say("ABORT  no lidar data")
                return 1
            say(f"SCAN   turning 360 deg in {SCAN_STEPS} steps - keep 1 m clear around him (ESC stops)")
            objs = await self.scan()
            doors = self.report(objs)
            if self.scan_only:
                return 0
            if not doors:
                say("No opening found. Face him toward the door from 1-3 m and run again.")
                return 0
            if self.auto_go:
                if doors[0]["kind"] != "door":
                    say("GO     no door found - not walking. Put him within 2-3 m of the door and rerun.")
                    return 2
                door = doors[0]
                say(f"GO     auto-selected door #1 ({door['width_m']:.2f} m wide, {door['distance_m']:.2f} m away)")
            else:
                door = await self.choose(doors)
            r = await self.go(door)
            return 0 if r["result"] == "through" else 2
        except QuitRequested:
            say("Stopped by ESC / Ctrl+C")
            return 0
        except TelemetryLost as e:
            print(loud_telemetry(str(e)))
            return 3
        except RangingUnavailable as e:
            say(f"ABORT  lidar: {e}")
            return 1
        except asyncio.TimeoutError as e:
            say(f"ABORT  robot did not answer: {e or 'request timed out'}")
            return 1

    async def finish(self):
        if self.feed:
            await self.feed.stop()
        print(self.drift.banner())
        print(export_map(self.log_path.with_suffix(".map"), self.vmap, self.drift, source=str(self.log_path)))
        print(f"log: {self.log_path}   replay data: {self.log_path.with_suffix('.sensors')}")
        if self.viz and self.hold_s:
            print(f"viewer stays up {self.hold_s} s: {self.viz.url}", flush=True)
            await asyncio.sleep(self.hold_s)


async def amain():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--scan-only", action="store_true")
    p.add_argument("--go", action="store_true", help="no confirmation: go through door #1 if one is found")
    p.add_argument("--viz", action="store_true", help="live Rerun viewer (map, lidar, camera)")
    p.add_argument("--hold", type=int, default=0, help="keep the viewer up this many s after the run")
    a, _ = p.parse_known_args()
    t = DoorTest(scan_only=a.scan_only, go=a.go, viz=a.viz, hold_s=a.hold)
    loop = asyncio.get_running_loop()
    install_quit_handlers(loop, t.quit)
    tty = sys.stdin.isatty()
    if tty:
        loop.add_reader(sys.stdin.fileno(), t.on_stdin)
    try:
        return await t.run()
    finally:
        if tty:
            loop.remove_reader(sys.stdin.fileno())
        await t.robot.shutdown()
        await t.finish()


if __name__ == "__main__":
    if sys.stdin.isatty():
        run_app(amain)
    else:                                # headless (--go): no keyboard; Ctrl+C / SIGTERM still stop him
        try:
            sys.exit(asyncio.run(amain()))
        except KeyboardInterrupt:
            sys.exit(130)
