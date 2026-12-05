#!/usr/bin/env python3
"""Walk straight up (or, with --down, down) a flight of stairs in front of him, then a few steps, then stop.

  ./run.sh stairs [--viz]

Set him on the floor facing the stairs, 0.5-2 m back, square to them. The Go2's own
walking gait does the climbing; this script only walks straight (IMU heading hold) at a
speed he actually walks at, and decides when he is done from his height (lidar odometry z):
  - flat run-up: walk; the lidar lane stop is OFF (the first riser is expected)
  - climbing: body height rising (> CLIMB_START_M above the start)
  - top: height has not risen for LEVEL_RUN_M of travel -> walk AFTER_TOP_M more -> stop
Stops by itself if forward progress stalls (a foot caught on a step, or a wall), after
MAX_DIST_M / MAX_TIME_S, on ESC / Ctrl+C, or on telemetry loss.
--down: start at the top, facing down; descent detected by nose-down pitch, 0.25 m/s on the
stairs. Have a spotter at the bottom.
"""
import argparse
import asyncio
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

SPEED = 0.3            # m/s on the flat (below ~0.2 he steps in place)
CLIMB_SPEED = 0.4      # while pitched up: a firmer push (12-04: stalled on the last step at 0.3)
DESCEND_SPEED = 0.35   # going down (12-04: 0.25 crept at ~0.04 m/s and stalled two-thirds down)
# 12-04 first try: his height reading DROPPED 5-10 cm on the stairs while he pitched nose-up
# 17-25 deg, so climbing is detected from pitch (IMU rpy[1], negative = nose up), not height.
CLIMB_PITCH_DEG = 8.0  # nose up more than this = on the stairs
LEVEL_PITCH_DEG = 5.0  # back under this for LEVEL_HOLD_S = at the top
LEVEL_HOLD_S = 0.5
AFTER_TOP_M = 0.6      # "a few steps" after the top
STALL_S, STALL_M = 1.2, 0.05            # on the flat
CLIMB_STALL_S, CLIMB_STALL_M = 3.0, 0.03  # on the stairs: slower, and the last step takes effort
MAX_DIST_M, MAX_TIME_S = 8.0, 75.0
K_YAW, Z_MIN, Z_MAX = 2.5, 0.25, 0.7   # firmer heading hold (12-04: he reached the top angled left)


def say(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


async def main(args):
    from feed import LiveFeed, Recorder
    from mapping import DriftTracker, VoxelMap
    from nav import Nav, TelemetryLost, loud_telemetry
    from ranging import Ranger
    from robot import QuitRequested, Robot, install_quit_handlers

    q = asyncio.Event()
    install_quit_handlers(asyncio.get_running_loop(), q)
    r = Robot(q)
    nav = Nav(r, q)
    log = Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-stairs.jsonl")
    Path("runs").mkdir(exist_ok=True)
    viz = feed = None
    if args.viz:
        import viz as vizmod
        vmap = VoxelMap()
        viz = vizmod.Viz(log.stem, vmap=vmap)
        say(f"VIZ  {viz.url}")
    rows = []
    try:
        await r.connect()
        say(await r.apply_avoid(False))
        say(f"BalanceStand -> {await r.sport('BalanceStand')}")
        say(await nav.start(video=bool(viz)))
        if viz:
            feed = LiveFeed(r, nav, viz=viz, recorder=Recorder(log.with_suffix(".sensors")), vmap=vmap,
                            drift=DriftTracker(), ranger=Ranger(nav))
            feed.start(lidar=True)
        await nav.pause(1.0)
        say(f"BATTERY {nav.battery_text()}")

        def xyz():
            (x, y, z), _ = nav.pose3()
            return x, y, z

        x0, y0, z0 = xyz()
        yaw0 = nav.yaw
        phase, top_at, level_since = "run-up", None, None

        def mark(m):
            say(m)
            if viz:
                viz.event(time.time(), m, level="WARN" if "STALL" in m or "limit" in m else "INFO")
        hist = []
        t0 = time.monotonic()
        tick = 1.0 / r.rate_hz()
        down = args.down
        word = "descending" if down else "climbing"
        mark(f"STAIRS {'DOWN' if down else 'UP'}  run-up: walking straight at {SPEED} m/s")
        result = None
        while True:
            await nav.pause(tick)
            now = time.monotonic()
            x, y, z = xyz()
            d = math.hypot(x - x0, y - y0)
            rise = z - z0
            nose_up = 0.0 if nav.pitch is None else -math.degrees(nav.pitch)   # + = nose up
            tilt = -nose_up if down else nose_up          # + = into the stairs' direction
            if phase == "run-up" and tilt > CLIMB_PITCH_DEG:
                phase = "climbing"
                hist = []
                mark(f"{word.upper()}  at {d:.2f} m (nose {'down' if down else 'up'} {abs(nose_up):.0f} deg)")
            if phase == "climbing":
                if tilt < LEVEL_PITCH_DEG:
                    level_since = level_since or now
                    if now - level_since >= LEVEL_HOLD_S:
                        phase, top_at = "top", d
                        mark(f"{'BOTTOM' if down else 'TOP'}  at {d:.2f} m - {AFTER_TOP_M} m more, then stop")
                else:
                    level_since = None
            if phase == "top" and d - top_at >= AFTER_TOP_M:
                result = f"done: {'down' if down else 'up'} the stairs, walked {d:.2f} m in all"
                break
            win_s, win_m = (CLIMB_STALL_S, CLIMB_STALL_M) if phase == "climbing" else (STALL_S, STALL_M)
            hist.append((now, d))
            while hist and now - hist[0][0] > win_s:
                hist.pop(0)
            if now - t0 > 1.5 and hist and now - hist[0][0] >= win_s * 0.9 and d - hist[0][1] < win_m:
                result = f"STALLED at {d:.2f} m, nose up {nose_up:.0f} deg ({phase}) - stopped"
                break
            if d > MAX_DIST_M or now - t0 > MAX_TIME_S:
                result = f"limit reached at {d:.2f} m ({phase})"
                break
            e = math.atan2(math.sin(yaw0 - nav.yaw), math.cos(yaw0 - nav.yaw))
            zc = 0.0 if abs(e) < math.radians(1.5) else math.copysign(min(max(K_YAW * abs(e), Z_MIN), Z_MAX), e)
            on_stairs = CLIMB_SPEED if not down else DESCEND_SPEED
            r.drive(on_stairs if phase == "climbing" else SPEED, 0, zc)
            if len(rows) % 3 == 0:
                rows.append([round(now - t0, 2), round(d, 3), round(rise, 3), phase,
                             round(nose_up, 1)])
            else:
                rows.append(None)
        r.drive(0, 0, 0)
        mark(f"RESULT {result}")
        log.write_text(json.dumps({"result": result, "cols": ["t", "dist", "rise", "phase", "nose_up_deg"],
                                   "trace": [x for x in rows if x]}))
        return 0
    except QuitRequested:
        say("stopped (ESC / Ctrl+C)")
        return 0
    except TelemetryLost as e:
        print(loud_telemetry(str(e)))
        return 3
    finally:
        await r.shutdown()
        if feed:
            await feed.stop()
        if viz:
            say(f"viewer stays up 10 min for review: {viz.url}")
            await asyncio.sleep(600)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Walk up the stairs ahead, a few steps more, stop.")
    ap.add_argument("--viz", action="store_true")
    ap.add_argument("--down", action="store_true", help="go DOWN the stairs ahead (start at the top, facing down)")
    ap.add_argument("--mode"), ap.add_argument("--ip")
    sys.exit(asyncio.run(main(ap.parse_args())))
