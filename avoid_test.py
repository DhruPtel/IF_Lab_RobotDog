#!/usr/bin/env python3
"""Does obstacle avoidance clamp motion? Measure it in one clear spot.

Four 1.5 s forward trials, turning 180 deg between them so he walks back and
forth over the same floor. Distance is measured from rt/utlidar/robot_pose.

  A  avoidance OFF  sport Move 1008, x=0.3 m/s        baseline in real m/s
  B  avoidance OFF  joystick, stick 0.3               is 0.3 stick slow on its own?
  C  avoidance ON   joystick, stick 0.3               what agent.py does today
  D  avoidance ON   avoidance-API Move 1003, x=0.3    AVOID_DRIVE_PATH = "api"

No LLM, no camera. ESC or Ctrl+C stops him. Leaves avoidance OFF at the end
(the default for every script now). Results print as a table and go to
runs/<ts>-avoidtest.jsonl.

  ./run.sh avoidtest --doorway [--seconds 3]

Doorway mode answers "does avoidance refuse a gap he can physically walk
through?". Put him on a start mark ~1 m in front of the doorway, facing it.
Three trials, same start, the operator puts him back on the mark between
trials and presses SPACE (no about-faces - he'd walk into the frame):

  C  avoidance ON   joystick stick 0.3      what --avoid does
  B  avoidance OFF  joystick stick 0.3      SAME command, avoidance the only change
  A  avoidance OFF  sport Move 0.3 m/s      what the agent does by default now

C vs B is the clean comparison (identical units). Each row also records the
per-direction minimum of rt/lf/sportmodestate range_obstacle during the
trial, i.e. what the dog thought was around it (all zeros = the avoidance
service is down, see RUNBOOK). WITH AVOIDANCE OFF HE WILL WALK INTO THE
FRAME IF HE'S MISALIGNED - stand at the doorway with the remote.
"""
import asyncio
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import robot as robotmod
from nav import Nav, TelemetryLost, loud_telemetry
from robot import (
    JOY_TOPIC,
    ConnectFailed,
    QuitRequested,
    Robot,
    install_quit_handlers,
    read_keys,
    run_app,
)

TRIAL_S = 1.5
DOORWAY_TRIAL_S = 3.0
VALUE = 0.3
SETTLE_S = 1.0


class AvoidTest:
    def __init__(self, doorway=False, seconds=None):
        self.doorway = doorway
        self.trial_s = seconds or (DOORWAY_TRIAL_S if doorway else TRIAL_S)
        self.go = asyncio.Event()           # SPACE in doorway mode
        self.range_min = None
        self.quit = asyncio.Event()
        self.robot = Robot(self.quit)
        self.nav = Nav(self.robot, self.quit)
        Path("runs").mkdir(exist_ok=True)
        self.log_path = Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-avoidtest.jsonl")
        self.results = []

    def on_stdin(self):
        keys = read_keys()
        if any(k in ("ESC", "CTRL_C", "EOF") for k in keys):
            self.quit.set()
        if " " in keys:
            self.go.set()

    def on_state(self, d):
        """Nav.state_tap: gets each sportmodestate data dict. Never subscribe to
        that topic here - the driver keeps one callback per topic, so it would
        replace Nav's and stop the IMU (-> TELEMETRY LOST 3 s into trial A)."""
        try:
            r = [float(v) for v in d["range_obstacle"]]
            if self.range_min is None:
                self.range_min = r
            else:                              # per-direction minimum over the trial
                self.range_min = [min(a, b) for a, b in zip(self.range_min, r)]
        except Exception:
            pass

    async def wait_space(self, what):
        self.go.clear()
        self.say(f">>> {what}: put him on the start mark facing the doorway, then SPACE (ESC quits)")
        while not self.go.is_set():
            await self.nav.pause(0.1)       # keeps the telemetry check and ESC live

    def say(self, line):
        sys.stdout.write(f"\r\033[K{time.strftime('%H:%M:%S')}  {line}\n")
        sys.stdout.flush()

    # explicit senders, so each trial uses exactly one path regardless of state
    def send_sport(self, x):
        self.robot._noreply(robotmod.SPORT_TOPIC, robotmod.SPORT_CMD["Move"], {"x": x, "y": 0, "z": 0})

    def send_joy(self, x):
        self.robot.conn.datachannel.pub_sub.publish_without_callback(
            JOY_TOPIC, {"lx": 0.0, "ly": x, "rx": 0.0, "ry": 0.0, "keys": 0})

    def send_avoid_api(self, x):
        self.robot._noreply(robotmod.AVOID_TOPIC, robotmod.OBSTACLES_AVOID_API["MOVE"],
                            {"x": x, "y": 0, "yaw": 0, "mode": 0})

    async def set_avoid(self, on):
        state, code = await self.robot.set_avoid(on)
        self.say(f"avoidance -> {state} (code {code})")
        return state

    async def trial(self, label, desc, sender, hz):
        if self.doorway:
            await self.wait_space(f"trial {label}")
        await self.nav.pause(SETTLE_S)
        p0, h0 = self.nav.position(), self.nav.heading()
        self.range_min = None
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.trial_s:
            sender(VALUE)
            await self.nav.pause(1.0 / hz)
        for _ in range(3):
            sender(0.0)
            await self.nav.pause(0.05)
        await self.nav.pause(SETTLE_S)          # let him stop before measuring
        p1, h1 = self.nav.position(), self.nav.heading()
        dist = math.hypot(p1[0] - p0[0], p1[1] - p0[1]) if p0 and p1 else None
        row = {"trial": label, "desc": desc, "seconds": self.trial_s, "value": VALUE,
               "mode": "doorway" if self.doorway else "open",
               # per-direction minimum of range_obstacle during the trial; the
               # order is the firmware's (not documented by the library)
               "range_obstacle_min_m": None if self.range_min is None else [round(v, 2) for v in self.range_min],
               "dist_m": None if dist is None else round(dist, 3),
               "speed_mps": None if dist is None else round(dist / self.trial_s, 3),
               "yaw_change_deg": round(((h1 - h0 + 180) % 360) - 180, 1),
               "avoid_on": self.robot.avoid_on, "p0": p0, "p1": p1}
        self.results.append(row)
        with self.log_path.open("a") as f:
            f.write(json.dumps({"t": datetime.now().isoformat(timespec="milliseconds"), **row}) + "\n")
        self.say(f"{label}: {desc:<44} moved {row['dist_m']} m -> {row['speed_mps']} m/s"
                 f"  range_obstacle min {row['range_obstacle_min_m']}")

    async def about_face(self):
        await self.nav.pause(0.5)
        turned = await self.nav.turn_by(180)
        self.say(f"   turned {turned:.0f} deg")

    async def run(self):
        try:
            await self.robot.connect()
        except QuitRequested:
            print("Aborted before connecting.")
            return 1
        except ConnectFailed as e:
            print(e)
            return 1
        try:
            self.say(f"BalanceStand -> code {await self.robot.sport('BalanceStand')}")
            self.say(await self.nav.start(video=False))
            if not self.nav.telemetry_ok():
                self.say("ABORT  IMU/odometry not streaming - can't measure (reconnect or power-cycle)")
                return 1
            self.nav.state_tap = self.on_state
            if self.doorway:
                await self.run_doorway()
                return 0
            print(">>> AVOIDANCE TEST - 4 short forward trials, ESC to stop <<<")

            await self.set_avoid(False)
            await self.trial("A", "avoid OFF, sport Move x=0.3 m/s", self.send_sport, robotmod.SPORT_RATE_HZ)
            await self.about_face()
            await self.trial("B", "avoid OFF, joystick stick 0.3", self.send_joy, robotmod.JOYSTICK_RATE_HZ)
            await self.about_face()

            if await self.set_avoid(True) is not True:
                self.say("avoidance did not confirm ON - trials C/D skipped")
            else:
                await self.trial("C", "avoid ON, joystick stick 0.3", self.send_joy, robotmod.JOYSTICK_RATE_HZ)
                await self.about_face()
                await self.robot.set_api_control(True)
                self.say(f"   USE_REMOTE_COMMAND_FROM_API handover -> {self.robot.api_control}")
                await self.trial("D", "avoid ON, avoid-API Move 1003 x=0.3", self.send_avoid_api, robotmod.SPORT_RATE_HZ)
                await self.robot.set_api_control(False)

            self.print_results("same spot")
        except QuitRequested:
            self.say("Stopped by ESC / Ctrl+C")
        except TelemetryLost as e:
            print(loud_telemetry(str(e)))
            return 3
        except asyncio.TimeoutError as e:
            self.say(f"ABORT  robot did not answer: {e or 'request timed out'}")
            return 1
        finally:
            try:
                await self.robot.set_api_control(False)
                if self.robot.connected and self.robot.avoid_on is not False:
                    await self.robot.set_avoid(False)           # leave it OFF (the default)
            except Exception:
                pass
        return 0

    def print_results(self, where):
        print(f"\n=== Results ({self.trial_s:g} s each, {where}) ===")
        for r in self.results:
            print(f"  {r['trial']}  {r['desc']:<44} {r['dist_m']} m   {r['speed_mps']} m/s"
                  f"   range_obstacle min {r['range_obstacle_min_m']}")
        print(f"Log: {self.log_path}")

    async def run_doorway(self):
        print(f">>> DOORWAY TEST - 3 forward trials of {self.trial_s:g} s from the same mark. "
              "Avoidance is OFF for B and A: stand by with the remote. ESC stops. <<<")
        if await self.set_avoid(True) is not True:
            self.say("avoidance did not confirm ON - trial C skipped")
        else:
            await self.trial("C", "avoid ON,  joystick stick 0.3", self.send_joy, robotmod.JOYSTICK_RATE_HZ)
        await self.set_avoid(False)
        await self.trial("B", "avoid OFF, joystick stick 0.3", self.send_joy, robotmod.JOYSTICK_RATE_HZ)
        await self.trial("A", "avoid OFF, sport Move x=0.3 m/s", self.send_sport, robotmod.SPORT_RATE_HZ)
        self.print_results("doorway, same start mark")


async def amain():
    import argparse
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--doorway", action="store_true")
    p.add_argument("--seconds", type=float)
    args, _ = p.parse_known_args()
    a = AvoidTest(doorway=args.doorway, seconds=args.seconds)
    loop = asyncio.get_running_loop()
    install_quit_handlers(loop, a.quit)
    loop.add_reader(sys.stdin.fileno(), a.on_stdin)
    try:
        return await a.run()
    finally:
        loop.remove_reader(sys.stdin.fileno())
        await a.robot.shutdown()


if __name__ == "__main__":
    run_app(amain)
