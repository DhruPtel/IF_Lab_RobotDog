#!/usr/bin/env python3
"""Turn accuracy test: asked vs actually turned, for the agent's turn().
MOVES THE DOG: stands, then turns in place only (clear a 1 m circle).

  ./run.sh turntest [--turns 10,-10,5,-5,15,-15,30,-30,45,-45,90,-90,180,-180]

Each turn goes through nav.turn_by (closed loop via nav.turn_to since
2026-12-03; before that, asked 10 deg gave 2.7-4.9). After each turn it
waits for him to settle and reads the IMU heading. Starts 3 s after READY;
ESC / Ctrl+C = StopMove. Log: runs/<ts>-turntest.jsonl.
"""
import argparse
import asyncio
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import nav as navmod
from nav import Nav, TelemetryLost, loud_telemetry, wrap180
from robot import ConnectFailed, QuitRequested, Robot, avoid_requested, install_quit_handlers, read_keys, run_app

TURNS = [10, -10, 5, -5, 15, -15, 30, -30, 45, -45, 90, -90, 180, -180]
SETTLE_S = 1.0


def say(line):
    sys.stdout.write(f"\r\033[K{time.strftime('%H:%M:%S')}  {line}\n")
    sys.stdout.flush()


class TurnTest:
    def __init__(self, turns):
        self.turns = turns
        self.quit = asyncio.Event()
        self.robot = Robot(self.quit)
        self.nav = Nav(self.robot, self.quit)
        self.rows = []
        Path("runs").mkdir(exist_ok=True)
        self.log_path = Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-turntest.jsonl")

    def on_stdin(self):
        if any(k in ("ESC", "CTRL_C", "EOF") for k in read_keys()):
            self.quit.set()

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
            say(f"BalanceStand -> code {await self.robot.sport('BalanceStand')}")
            say(await self.nav.start(video=False))
            if not self.nav.imu_ok():
                say("ABORT  no IMU")
                return 1
            say(f"READY  {len(self.turns)} turns, starting in 3 s (ESC stops)  "
                f"tol {navmod.EXACT_TOL_DEG} deg, lag {navmod.EXACT_LAG_S} s, min yaw {navmod.EXACT_MIN_Z}")
            await self.nav.pause(3)
            for i, deg in enumerate(self.turns, 1):
                h0, t0 = self.nav.heading(), time.monotonic()
                trace = []
                reported = await self.nav.turn_by(deg, trace=trace)
                await self.nav.pause(SETTLE_S)
                actual = wrap180(self.nav.heading() - h0) if abs(deg) < 180 else reported
                if abs(deg) >= 180:      # wrap180 can't tell +180 from -180: trust the accumulated value
                    actual = reported + wrap180(self.nav.heading() - (h0 + reported))
                row = {"i": i, "asked": deg, "actual": round(actual, 2), "error": round(actual - deg, 2),
                       "reported": round(reported, 2), "seconds": round(time.monotonic() - t0, 1),
                       "zmin_after": self.nav.turn_zmin, "k_after": self.nav.turn_k,
                       "g_after": self.nav.turn_g, "trace": trace}
                self.rows.append(row)
                with self.log_path.open("a") as f:
                    f.write(json.dumps(row) + "\n")
                say(f"[{i:2}/{len(self.turns)}] asked {deg:+5.0f}  turned {actual:+7.2f}  error {actual - deg:+5.2f}  "
                    f"({row['seconds']} s, min yaw {self.nav.turn_zmin:.2f}, k {self.nav.turn_k:+.2f})")
        except QuitRequested:
            say("Stopped by ESC / Ctrl+C")
        except TelemetryLost as e:
            print(loud_telemetry(str(e)))
            return 3
        except asyncio.TimeoutError as e:
            say(f"ABORT  robot did not answer: {e or 'request timed out'}")
            return 1
        return 0

    def report(self):
        if not self.rows:
            return
        errs = [abs(r["error"]) for r in self.rows]
        small = [abs(r["error"]) for r in self.rows if abs(r["asked"]) <= 15]
        print(f"\n{len(self.rows)} turns: mean |error| {statistics.mean(errs):.2f} deg, worst {max(errs):.2f}"
              + (f"; turns <= 15 deg: mean |error| {statistics.mean(small):.2f}, worst {max(small):.2f}" if small else "")
              + f", mean time {statistics.mean(r['seconds'] for r in self.rows):.1f} s")
        print(f"learned: minimum yaw command {self.nav.turn_zmin:.2f} (starts {navmod.EXACT_MIN_Z}), "
              f"coast k {self.nav.turn_k:+.3f} s (starts {navmod.EXACT_LAG_S}), "
              f"pulse gain {self.nav.turn_g:.0f} deg/s (starts {navmod.EXACT_PULSE_G})")
        print(f"log (with per-turn traces): {self.log_path}")


async def amain():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--turns", default=",".join(str(t) for t in TURNS))
    a, _ = p.parse_known_args()
    t = TurnTest([float(x) for x in a.turns.split(",") if x])
    loop = asyncio.get_running_loop()
    install_quit_handlers(loop, t.quit)
    loop.add_reader(sys.stdin.fileno(), t.on_stdin)
    try:
        return await t.run()
    finally:
        loop.remove_reader(sys.stdin.fileno())
        await t.robot.shutdown()
        t.report()


if __name__ == "__main__":
    run_app(amain)
