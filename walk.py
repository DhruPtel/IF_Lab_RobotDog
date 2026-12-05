#!/usr/bin/env python3
"""Guarded straight walk: goes while the lane ahead is clear, stops for a wall or
object IN the lane, stops if he bumps into something. Door frames beside him
don't stop him.

  ./run.sh walk                 2.5 m straight ahead
  ./run.sh walk --dist 4 --viz  4 m, with the live map/camera in the browser

guarded_forward() is also what agent.py's move("forward") uses.

Why it's built this way (2026-12-04 on the dog):
  - commands under ~0.2 m/s make him step in place without moving: WALK_SPEED 0.3
  - lidar stops on cells BESIDE him (door frames) stopped him in doorways that
    he then walked through fine: only the lane in front of the nose counts
  - with no stops at all he walked through the door and into the wall behind it:
    so the lane check stays, sized to his body (0.31 m + LANE_MARGIN_M a side)
  - single lidar windows can blip: a lane hit must show in 2 windows, unless it's
    already inside HARD_STOP_M
  - he curved 14 deg over 2.5 m: heading held on the IMU with a minimum yaw
    command he actually responds to (0.25)
"""
import argparse
import asyncio
import math
import sys
import time

import numpy as np

from ranging import BODY_LENGTH_M, BODY_WIDTH_M, RangingUnavailable

# ─── Configuration ───────────────────────────────────────────────────
WALK_SPEED = 0.3          # m/s; below ~0.2 he steps in place
LANE_MARGIN_M = 0.0       # per side, on top of BODY_WIDTH_M (now 0.36 m incl. legs; 12-04: 0.31 + 0.04 caught
                          # the door frame base, 0.31 + 0.02 let the legs scrape)
STOP_AT_M = 0.30          # stop when the nose is this close to something in the lane
HARD_STOP_M = 0.15        # ... immediately (no second window) if this close
BUMP_WINDOW_S = 0.8       # commanded forward but under BUMP_PROGRESS_M in this long -> bumped
BUMP_PROGRESS_M = 0.05
BUMP_GRACE_S = 1.0        # start-up: don't judge progress in the first second
LIDAR_MAX_AGE_S = 1.0
DROP_CHECK_OVER_M = 1.0   # walks longer than this get a camera stairs/drop-off check first
K_YAW, Z_MIN, Z_MAX, YAW_DEAD_DEG = 2.0, 0.25, 0.6, 1.5
# ─────────────────────────────────────────────────────────────────────


def lane_clearance(snap, pose_xy, yaw):
    """Nose-to-nearest-cell distance in his lane, from the CURRENT pose
    (cells re-projected, so it's right even mid-stride). None = clear to the window edge."""
    X, Y = snap.odom_cells()
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = X - pose_xy[0], Y - pose_xy[1]
    a, b = dx * c + dy * s, -dx * s + dy * c
    m = (a > BODY_LENGTH_M / 2 - 0.02) & (np.abs(b) <= BODY_WIDTH_M / 2 + LANE_MARGIN_M)
    return float(a[m].min()) - BODY_LENGTH_M / 2 if m.any() else None


def lane_hits(snap, pose_xy, yaw, reach=STOP_AT_M + 0.05):
    """Odom (x, y) of the lane cells within `reach` of the nose, and the lane outline."""
    X, Y = snap.odom_cells()
    c, s = math.cos(yaw), math.sin(yaw)
    dx, dy = X - pose_xy[0], Y - pose_xy[1]
    a, b = dx * c + dy * s, -dx * s + dy * c
    half = BODY_WIDTH_M / 2 + LANE_MARGIN_M
    m = (a > BODY_LENGTH_M / 2 - 0.02) & (np.abs(b) <= half) & (a <= BODY_LENGTH_M / 2 + reach)
    far = BODY_LENGTH_M / 2 + reach
    lane = [(pose_xy[0] + u * c - v * s, pose_xy[1] + u * s + v * c)
            for u, v in ((BODY_LENGTH_M / 2, half), (far, half), (far, -half), (BODY_LENGTH_M / 2, -half),
                         (BODY_LENGTH_M / 2, half))]
    return np.stack([X[m], Y[m]], 1), lane


async def guarded_forward(nav, ranger, robot, dist=None, seconds=None, speed=WALK_SPEED, say=None, trace=None,
                          viz=None, confirm=None):
    """Walk straight ahead until dist metres (odometry) or seconds pass, or the
    lane is blocked, or he bumps. Returns {result, reason, walked_m, clear_ahead_m}.
    result: done | wall | bumped | refused | lidar.
    confirm (camcheck.CameraConfirm): when the lidar would stop him, the camera is asked;
    CLEAR lets him go on for CAMERA_LEG_M with the lane check suspended (bump stop stays on)."""
    from camcheck import CAMERA_LEG_M, MAX_OVERRIDES
    overrides, override_until, camera_notes = 0, -1.0, []
    say = say or (lambda m: None)
    from mapping import quat_yaw

    def pose():
        (x, y, _), q = nav.pose3()
        return np.array([x, y]), quat_yaw(q)

    try:
        P0, _ = pose()
        clear = lane_clearance(ranger.snapshot(), *pose())
    except RangingUnavailable as e:
        return {"result": "lidar", "reason": f"no lidar: {e}", "walked_m": 0.0, "clear_ahead_m": None,
                "camera_overrides": 0, "camera_notes": []}
    if viz:
        viz.clear_stop(time.time())
    plan = dist if dist is not None else (seconds or 0) * speed
    if confirm is not None and plan > DROP_CHECK_OVER_M and hasattr(confirm, "drop_ahead"):
        drop, why = await confirm.drop_ahead(plan)
        if drop:
            return {"result": "refused", "reason": f"camera sees a drop-off / stairs ahead: {why}",
                    "walked_m": 0.0, "clear_ahead_m": clear, "camera_overrides": 0, "camera_notes": [why]}
    if clear is not None and clear < STOP_AT_M and confirm is not None:
        ok, why = await confirm(f"{clear:.2f} m in front of its nose")
        camera_notes.append(why)
        if ok:
            overrides, override_until = 1, CAMERA_LEG_M
            clear = None
    if clear is not None and clear < STOP_AT_M:
        if viz:
            hits, lane = lane_hits(ranger.snapshot(), *pose())
            viz.stop_reason(time.time(), f"refused: something {clear:.2f} m in front of the nose", hits,
                            nav.pose3()[0][2] - 0.15, lane)
        return {"result": "refused", "reason": f"something {clear:.2f} m in front of the nose, in his lane"
                + (f" (camera agrees: {camera_notes[-1]})" if camera_notes else ""),
                "walked_m": 0.0, "clear_ahead_m": round(clear, 2),
                "camera_overrides": overrides, "camera_notes": camera_notes}
    y0 = nav.yaw
    t0 = time.monotonic()
    t_end = t0 + (seconds if seconds is not None else (dist / speed) * 2.5 + 2)
    tick = 1.0 / robot.rate_hz()
    hits, last_win = 0, None
    hist = []                                    # (t, walked) for the bump check
    result = None
    try:
        while time.monotonic() < t_end:
            await nav.pause(tick)
            now = time.monotonic()
            P, yaw = pose()
            walked = float(np.hypot(*(P - P0)))
            if dist is not None and walked >= dist:
                result = ("done", f"walked {walked:.2f} m")
                break
            if now - ranger.t > LIDAR_MAX_AGE_S:
                result = ("lidar", f"lidar went quiet ({now - ranger.t:.1f} s)")
                break
            clear = lane_clearance(ranger.snapshot(), P, yaw)
            lidar_stop = None
            if walked < override_until:
                pass                                   # camera said CLEAR for this leg
            elif clear is not None and clear < HARD_STOP_M:
                lidar_stop = f"something {clear:.2f} m in front of the nose"
            elif clear is not None and clear < STOP_AT_M:
                if ranger.t != last_win:
                    hits, last_win = hits + 1, ranger.t
                if hits >= 2:
                    lidar_stop = f"wall/object {clear:.2f} m ahead in his lane"
            else:
                hits = 0
            if lidar_stop:
                if confirm is not None and overrides < MAX_OVERRIDES:
                    robot.drive(0, 0, 0)
                    t_ask = time.monotonic()
                    ok, why = await confirm(f"{clear:.2f} m in front of its nose")
                    camera_notes.append(why)
                    t_end += time.monotonic() - t_ask
                    hist, hits = [], 0                 # the pause is not a bump
                    t0 = time.monotonic() - BUMP_GRACE_S * 0.5
                    if ok:
                        overrides += 1
                        override_until = walked + CAMERA_LEG_M
                        continue
                    lidar_stop += f" (camera agrees: {why})"
                result = ("wall", lidar_stop)
                break
            hist.append((now, walked))
            while hist and now - hist[0][0] > BUMP_WINDOW_S:
                hist.pop(0)
            if now - t0 > BUMP_GRACE_S and hist and now - hist[0][0] >= BUMP_WINDOW_S * 0.9 \
                    and walked - hist[0][1] < BUMP_PROGRESS_M:
                result = ("bumped", f"commanded forward but moved {walked - hist[0][1]:.2f} m in "
                                    f"{BUMP_WINDOW_S} s: blocked or bumped something")
                break
            e = math.atan2(math.sin(y0 - nav.yaw), math.cos(y0 - nav.yaw))      # + = turn left (CCW)
            z = 0.0
            if abs(e) > math.radians(YAW_DEAD_DEG):
                z = math.copysign(min(max(K_YAW * abs(e), Z_MIN), Z_MAX), e)
            robot.drive(speed, 0, z)
            if trace is not None:
                trace.append([round(now - t0, 2), round(walked, 3), None if clear is None else round(clear, 2),
                              round(math.degrees(e), 1), round(z, 2)])
        else:
            result = ("done", "time up")
    finally:
        robot.drive(0, 0, 0)
    P, yaw_now = pose()
    walked = float(np.hypot(*(P - P0)))
    if viz and result[0] in ("wall", "bumped", "lidar"):
        try:
            hits, lane = lane_hits(ranger.snapshot(), P, yaw_now) if result[0] == "wall" else (None, None)
        except RangingUnavailable:
            hits, lane = None, None
        viz.stop_reason(time.time(), f"{result[0]}: {result[1]}", hits, nav.pose3()[0][2] - 0.15, lane)
    say(f"WALK  {result[0]}: {result[1]} (walked {walked:.2f} m)")
    return {"result": result[0], "reason": result[1], "walked_m": round(walked, 2),
            "clear_ahead_m": None if clear is None else round(clear, 2),
            "camera_overrides": overrides, "camera_notes": camera_notes[-3:]}


# ── CLI ──────────────────────────────────────────────────────────────
async def main(args):
    from datetime import datetime
    from pathlib import Path
    import json
    from feed import LiveFeed, Recorder
    from mapping import DriftTracker, VoxelMap, export_map
    from nav import Nav, TelemetryLost, loud_telemetry
    from ranging import Ranger
    from robot import QuitRequested, Robot, install_quit_handlers

    from llm import ApiFatal, loud

    def say(m):
        print(time.strftime("%H:%M:%S"), m, flush=True)
        if viz:
            viz.event(time.time(), m)

    q = asyncio.Event()
    install_quit_handlers(asyncio.get_running_loop(), q)
    r = Robot(q)
    nav = Nav(r, q)
    ranger = Ranger(nav)
    vmap, drift = VoxelMap(), DriftTracker()
    log = Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-walk.jsonl")
    Path("runs").mkdir(exist_ok=True)
    confirm = None
    if args.camera:
        from camcheck import CameraConfirm, MODEL
        from llm import make_client, preflight
        try:
            client = make_client()
            await preflight(client, MODEL)
        except ApiFatal as e:
            print(loud(str(e)))
            return 2
        confirm = "pending"
    viz = None
    if args.viz:
        import viz as vizmod
        viz = vizmod.Viz(log.stem, vmap=vmap)
        say(f"VIZ  open {viz.url}   (reload the page if it shows an old run)")
    feed, trace = None, []
    try:
        await r.connect()
        say(await r.apply_avoid(False))
        code = await r.sport("BalanceStand")
        say(f"BalanceStand -> code {code}")
        if code != 0:
            say("ABORT  the dog refused to stand - power-cycle him")
            return 1
        say(await nav.start(video=bool(viz) or bool(confirm)))
        if confirm:
            confirm = CameraConfirm(nav, client, say=say)
        feed = LiveFeed(r, nav, viz=viz, recorder=Recorder(log.with_suffix(".sensors")), vmap=vmap,
                        drift=drift, ranger=ranger)
        feed.start(lidar=True)
        for _ in range(40):
            if ranger.msgs >= 2:
                break
            await nav.pause(0.1)
        res = await guarded_forward(nav, ranger, r, dist=args.dist, say=say, trace=trace, viz=viz, confirm=confirm)
        log.write_text(json.dumps({**res, "trace_cols": ["t", "walked", "clear_ahead", "hdg_err", "yaw_cmd"],
                                   "trace": trace}))
        return 0
    except QuitRequested:
        say("stopped (ESC/Ctrl+C)")
        return 0
    except ApiFatal as e:                         # camera check failed: stop loudly, never walk blind
        print(loud(str(e)))
        return 2
    except TelemetryLost as e:
        print(loud_telemetry(str(e)))
        return 3
    finally:
        await r.shutdown()
        if feed:
            await feed.stop()
        print(export_map(log.with_suffix(".map"), vmap, drift, source=str(log)))
        if viz and args.hold:
            print(f"viewer stays up {args.hold} s: {viz.url}", flush=True)
            await asyncio.sleep(args.hold)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Guarded straight walk (stops for walls in his lane and bumps).")
    ap.add_argument("--dist", type=float, default=2.5)
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--camera", action="store_true", help="when the lidar wants to stop, ask the camera (Claude) to confirm")
    ap.add_argument("--hold", type=int, default=600, help="with --viz: keep the viewer up this long after")
    ap.add_argument("--mode"), ap.add_argument("--ip")
    sys.exit(asyncio.run(main(ap.parse_args())))
