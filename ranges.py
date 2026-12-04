#!/usr/bin/env python3
"""Read-only: the dog's own range_obstacle next to our lidar ranges, once a second.
Sends NO motion, stand or StopMove, and doesn't touch the avoidance switch.

  ./run.sh ranges

Each line: the four rt/lf/sportmodestate range_obstacle floats (r0..r3,
order undocumented), then our ranging.range_at at 0 / 90 / 180 / 270 deg
(ranging convention: 0 ahead, 90 LEFT, 180 behind, 270 RIGHT), twice: a
narrow 10 deg sector and a 90 deg quadrant, since we don't know how wide
the dog's own directions are. Put a box at a known bearing and watch which
r moves, and whether it tracks one of ours. "-" = nothing in lidar range.

range_obstacle reads all zeros when the dog's avoidance service is down
(README traps table); the avoidance state is printed at start.
ESC or Ctrl+C to stop.
"""
import asyncio
import sys
import time

from nav import Nav
from ranging import Ranger, RangingUnavailable
from robot import ConnectFailed, QuitRequested, Robot, install_quit_handlers, read_keys, run_app

BEARINGS = (0, 90, 180, 270)
SECTORS = (10, 90)
HEADER_EVERY = 20


def fmt(v):
    return "    -" if v is None else f"{v:5.2f}"


def header():
    ours = "  ".join(f"{b:>3}/{s:<2}" for s in SECTORS for b in BEARINGS)
    return (f"{'time':8}   dog range_obstacle r0..r3      |  ours range_at(bearing/fov), m\n"
            f"{'':8}   {'r0':>5} {'r1':>5} {'r2':>5} {'r3':>5} {'age':>5}  |  {ours}")


async def amain():
    quit_ev = asyncio.Event()
    robot = Robot(quit_ev)
    nav = Nav(robot, quit_ev)
    ranger = Ranger(nav)
    loop = asyncio.get_running_loop()
    install_quit_handlers(loop, quit_ev)
    loop.add_reader(sys.stdin.fileno(),
                    lambda: any(k in ("ESC", "CTRL_C", "EOF") for k in read_keys()) and quit_ev.set())
    try:
        await robot.connect()
    except QuitRequested:
        return 1
    except ConnectFailed as e:
        print(e)
        return 1
    try:
        robot.start_lidar(lambda pts, meta: ranger.on_lidar(pts, meta.get("resolution") or 0.05))
        print(await nav.start(video=False))
        try:
            avoid = await robot.get_avoid()
        except asyncio.TimeoutError:
            avoid = "NO REPLY (service down? range_obstacle may read zeros)"
        print(f"obstacle avoidance: {avoid}   (read only, not changed)   ESC / Ctrl+C to stop\n")
        n = 0
        while not quit_ev.is_set():
            if n % HEADER_EVERY == 0:
                print(header())
            dog = ranger.dog_ranges()
            d = " ".join(fmt(v) for v in dog[0]) + f" {dog[1]:5.1f}" if dog else "  (no range_obstacle yet)     "
            try:
                snap = ranger.snapshot()
                ours = "  ".join(f"{fmt(snap.range_at(b, s)):>6}" for s in SECTORS for b in BEARINGS)
            except RangingUnavailable as e:
                ours = f"unavailable: {e}"
            print(f"{time.strftime('%H:%M:%S')}   {d}  |  {ours}", flush=True)
            n += 1
            try:
                await asyncio.wait_for(quit_ev.wait(), 1.0)
            except asyncio.TimeoutError:
                pass
        return 0
    finally:
        loop.remove_reader(sys.stdin.fileno())
        await robot.close()                 # read-only teardown: no StopMove


if __name__ == "__main__":
    run_app(amain)
