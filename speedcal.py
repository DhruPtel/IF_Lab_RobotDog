#!/usr/bin/env python3
"""Speed calibration: does move("forward", T) really cover SPEED * T metres?
MOVES THE DOG: straight forward only, one trial per SPACE press.

  ./run.sh speedcal [--speed 0.3] [--trials 1,2,3,1,2,3,1,2,3]

The agent sizes moves as seconds x SPEED, and its prompt tells the model
seconds <= walking_clearance / SPEED. If he really does 0.25 m/s, every
such move is planned 20% long or short. This measures it two ways:
  - odometry: start -> end displacement from the dog's own pose
    (rt/utlidar/robot_pose, or leg odometry from sportmodestate when the
    lidar is down - the printout says which)
  - tape: you measure how far he went and type it in (cm). This also
    checks the odometry itself.

Procedure: tape a start mark and a straight lane of >= 1.5 m. For each
trial put his FRONT FEET on the mark facing down the lane, press SPACE; he
walks forward for T s and stops. Measure front feet to mark, type cm + Enter
(Enter alone = no tape reading). Between trials put him back on the mark
(the remote, or drive.py). ESC / Ctrl+C = StopMove and finish.

At the end: per-trial table, and a straight-line fit distance = v * T + d0
for odometry and tape (v = the real speed, d0 = start/stop lag), with the
SPEED value to use. Log: runs/<ts>-speedcal.jsonl.
"""
import argparse
import asyncio
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

from nav import Nav, TelemetryLost, loud_telemetry
from robot import (ConnectFailed, QuitRequested, Robot, ask_number, avoid_requested,
                   install_quit_handlers, read_keys, run_app)

SPEED = 0.3                          # agent.py's default
TRIALS = [1, 2, 3, 1, 2, 3, 1, 2, 3]  # seconds
SETTLE_S = 1.0


def say(line):
    sys.stdout.write(f"\r\033[K{time.strftime('%H:%M:%S')}  {line}\n")
    sys.stdout.flush()


def fit(rows, key):
    """Least squares d = v*T + d0 over rows that have `key`. None if < 2 distinct T."""
    pts = [(r["seconds"], r[key]) for r in rows if r.get(key) is not None]
    if len({t for t, _ in pts}) < 2:
        return None
    n = len(pts)
    mt, md = sum(t for t, _ in pts) / n, sum(d for _, d in pts) / n
    v = sum((t - mt) * (d - md) for t, d in pts) / sum((t - mt) ** 2 for t, _ in pts)
    d0 = md - v * mt
    rms = math.sqrt(sum((d - (v * t + d0)) ** 2 for t, d in pts) / n)
    return {"v_mps": round(v, 3), "d0_m": round(d0, 3), "rms_m": round(rms, 3), "n": n}


class SpeedCal:
    def __init__(self, speed, trials):
        self.speed, self.trials = speed, trials
        self.quit = asyncio.Event()
        self.robot = Robot(self.quit)
        self.nav = Nav(self.robot, self.quit)
        self.keys = asyncio.Queue()
        self.rows = []
        Path("runs").mkdir(exist_ok=True)
        self.log_path = Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-speedcal.jsonl")

    def on_stdin(self):
        for k in read_keys():
            if k in ("ESC", "CTRL_C", "EOF"):
                self.quit.set()
            else:
                self.keys.put_nowait(k)

    def log(self, **row):
        with self.log_path.open("a") as f:
            f.write(json.dumps({"t": datetime.now().isoformat(timespec="milliseconds"), **row}) + "\n")

    async def wait_space(self):
        while True:
            get = asyncio.ensure_future(self.keys.get())
            stop = asyncio.ensure_future(self.quit.wait())
            await asyncio.wait({get, stop}, return_when=asyncio.FIRST_COMPLETED)
            stop.cancel()
            if self.quit.is_set():
                get.cancel()
                raise QuitRequested()
            if get.result() == " ":
                return

    async def trial(self, i, secs):
        say(f"[{i}/{len(self.trials)}] {secs:g} s at {self.speed} - front feet on the mark, SPACE = go")
        await self.wait_space()
        await self.nav.pause(SETTLE_S)
        p0, h0, src, yaw0 = self.nav.position(), self.nav.heading(), self.nav.pose_source(), self.nav.yaw
        end = time.monotonic() + secs
        while time.monotonic() < end:
            self.robot.drive(self.speed, 0, 0)
            await self.nav.pause(1.0 / self.robot.rate_hz())
        self.robot.drive(0, 0, 0)
        await self.nav.pause(SETTLE_S)
        p1, h1 = self.nav.position(), self.nav.heading()
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        along = dx * math.cos(yaw0) + dy * math.sin(yaw0)
        side = -dx * math.sin(yaw0) + dy * math.cos(yaw0)
        turn = (h1 - h0 + 180) % 360 - 180
        say(f"    odometry ({src}): {math.hypot(dx, dy):.3f} m  (along {along:+.3f}, sideways {side:+.3f}, "
            f"heading {turn:+.1f} deg)   commanded {self.speed * secs:.2f} m")
        tape_cm = await ask_number("    tape distance, cm (Enter = skip): ", self.keys, self.quit)
        row = {"trial": i, "seconds": secs, "speed_cmd": self.speed, "commanded_m": round(self.speed * secs, 3),
               "odom_m": round(math.hypot(dx, dy), 3), "odom_along_m": round(along, 3),
               "odom_side_m": round(side, 3), "heading_change_deg": round(turn, 1), "pose_source": src,
               "tape_m": None if tape_cm is None else round(tape_cm / 100, 3),
               "path": self.robot.path_name(), "p0": p0, "p1": p1}
        self.rows.append(row)
        self.log(**row)

    def report(self):
        if not self.rows:
            print("\nNo trials.")
            return
        print(f"\n{'T s':>4} {'cmd m':>6} {'odom m':>7} {'tape m':>7} {'odom/tape':>9} {'side m':>7} {'turn':>6}")
        for r in self.rows:
            ratio = f"{r['odom_m'] / r['tape_m']:.3f}" if r["tape_m"] else "-"
            print(f"{r['seconds']:>4g} {r['commanded_m']:>6.2f} {r['odom_m']:>7.3f} "
                  f"{r['tape_m'] if r['tape_m'] is not None else '-':>7} {ratio:>9} "
                  f"{r['odom_side_m']:>+7.3f} {r['heading_change_deg']:>+6.1f}")
        fo, ft = fit(self.rows, "odom_m"), fit(self.rows, "tape_m")
        print(f"\nfit distance = v*T + d0   (commanded v = {self.speed})")
        for name, f in (("odometry", fo), ("tape", ft)):
            print(f"  {name:<9} " + ("need >= 2 different T" if f is None else
                                     f"v {f['v_mps']} m/s, d0 {f['d0_m']:+.3f} m, rms {f['rms_m']} m, n {f['n']}"))
        best = ft or fo
        if best:
            print(f"  -> for move(seconds): {best['v_mps']} m/s per commanded {self.speed} "
                  f"({100 * (best['v_mps'] / self.speed - 1):+.0f}%), from {'tape' if ft else 'odometry'}")
        self.log(event="summary", fit_odom=fo, fit_tape=ft)
        print(f"log: {self.log_path}")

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
            if self.robot.avoid_on:
                say("NOTE  avoidance ON: speed is stick deflection, not m/s (that's what this then measures)")
            say(f"BalanceStand -> code {await self.robot.sport('BalanceStand')}")
            say(await self.nav.start(video=False))
            if not self.nav.telemetry_ok():
                say("ABORT  IMU/odometry not streaming")
                return 1
            self.log(event="start", speed=self.speed, trials=self.trials, path=self.robot.path_name(),
                     pose_source=self.nav.pose_source())
            for i, secs in enumerate(self.trials, 1):
                await self.trial(i, secs)
            say("All trials done.")
        except QuitRequested:
            say("Stopped by ESC / Ctrl+C")
        except TelemetryLost as e:
            print(loud_telemetry(str(e)))
            return 3
        except asyncio.TimeoutError as e:
            say(f"ABORT  robot did not answer: {e or 'request timed out'}")
            return 1
        return 0


async def amain():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--speed", type=float, default=SPEED)
    p.add_argument("--trials", default=",".join(str(t) for t in TRIALS))
    args, _ = p.parse_known_args()
    s = SpeedCal(args.speed, [float(x) for x in args.trials.split(",") if x])
    loop = asyncio.get_running_loop()
    install_quit_handlers(loop, s.quit)
    loop.add_reader(sys.stdin.fileno(), s.on_stdin)
    try:
        return await s.run()
    finally:
        loop.remove_reader(sys.stdin.fileno())
        await s.robot.shutdown()
        s.report()


if __name__ == "__main__":
    run_app(amain)
