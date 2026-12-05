#!/usr/bin/env python3
"""Keyboard teleop for the Go2 (connection from .env / --mode / --ip, see robot.conn_target).

Keys:  W/S  forward/back     A/D  left/right     Q/E  turn left/right
       1/2/3/4  turn to heading 0/90/180/270 (clockwise from where he faced at start)
       [ / ]    turn exactly 90 deg left / right (closed loop on the IMU, +-1.5 deg)
       M  how far is everything (lidar sweep)    N  nearest obstacle
       G  pass the gap straight ahead (gap_pass.py; SPACE or a drive key cancels)
       H  measure the gap ahead only (what G would do; no motion)
       U  MoonWalk   I  Pose (toggle)   O  Dance1   B  obstacle avoidance on/off
       + / -  drive speed up/down    R  TrotRun on/off    L  cycle speed level
       SPACE  zero all (also leaves Pose, cancels a turn)   ESC or Ctrl+C  StopMove and quit
Any drive key cancels a 1-4 / [ ] turn. M/N switch the lidar on at first use.

Velocity goes out via robot.Robot.drive(): sport Move (api 1008) when
avoidance is off, through the obstacle-avoidance service when it is on.
"""
import asyncio
import json
import sys
import time
from datetime import datetime
from pathlib import Path

from robot import (
    SPORT_CMD,
    SPORT_CMD_MCF,
    ConnectFailed,
    QuitRequested,
    Robot,
    avoid_requested,
    install_quit_handlers,
    read_keys,
    run_app,
)
import robot as robotmod
from nav import Nav, TelemetryLost
from gap_pass import GapPass
from ranging import Ranger, RangingUnavailable

# ─── Configuration ───────────────────────────────────────────────────
SPEED = 0.3            # m/s for W/S and A/D (stick deflection on joystick path)
YAW = 0.6              # rad/s for Q/E
HOLD_TIMEOUT_S = 0.6   # axis returns to 0 if its key isn't seen this long
                       # (deadman; must exceed ~0.5 s keyboard repeat delay).
                       # None = latch until SPACE.
AVOID_AT_START = None  # None = follow --avoid (default OFF); True/False forces it
SPEED_STEP = 0.1       # +/- change to SPEED per keypress
SPEED_MIN = 0.1        # floor for +/- (no ceiling; joystick path saturates at 1.0)
# L cycles SpeedLevel (api 1015, {"data": n}). -1/0/1 = slow/normal/fast in
# the Unitree SDK; the library doesn't document the values, so check codes.
SPEED_LEVELS = [-1, 0, 1]

# Trick keys -> exact SPORT_CMD names. A name missing from SPORT_CMD disables
# its key (nothing is substituted). Velocity streaming pauses during a trick so
# zero-velocity commands don't cut it short; any drive key or SPACE resumes.
ACTION_KEYS = {"u": "MoonWalk", "i": "Pose", "o": "Dance1"}
ACTION_PARAMS = {"Pose": {"data": True}}   # per MCF example; exit with StopMove
HEADING_KEYS = {"1": 0.0, "2": 90.0, "3": 180.0, "4": 270.0}   # absolute, clockwise from start
STEP_KEYS = {"[": -90.0, "]": 90.0}                            # relative, + = right
SWEEP_STEP_DEG = 30           # M: sector width
LIDAR_WAIT_S = 3.0            # M/N: first press waits this long for the lidar
# ─────────────────────────────────────────────────────────────────────

KEYMAP = {  # key -> (axis, sign)
    "w": ("x", +1), "s": ("x", -1),
    "a": ("y", +1), "d": ("y", -1),
    "q": ("z", +1), "e": ("z", -1),
}


class Teleop:
    def __init__(self):
        self.quit = asyncio.Event()
        self.robot = Robot(self.quit)
        self.speed = abs(SPEED)
        self.yaw = abs(YAW)
        self.cmd = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.last_seen = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.ready = False
        self.streaming = True
        self.posed = False
        self.action_task = None
        self.avoid_task = None
        self.setting_task = None
        self.trot = False           # assumed off at start (no readback API)
        self.level = None           # from GetSpeedLevel at start, if it answers
        self.last_line = None
        self.nav = Nav(self.robot, self.quit)
        self.ranger = Ranger(self.nav)
        self.lidar_on = False
        self.turn_task = None
        self.range_task = None
        self.actions = {k: n for k, n in ACTION_KEYS.items() if n in SPORT_CMD}
        self.missing = {k: n for k, n in ACTION_KEYS.items() if n not in SPORT_CMD}

    # ── output ──────────────────────────────────────────────────────
    def notify(self, msg):
        sys.stdout.write("\r\033[K" + msg + "\n")
        sys.stdout.flush()
        self.last_line = None

    def avoid_label(self):
        s = self.robot.avoid_on
        return "AVOID ON" if s else ("AVOID OFF" if s is False else "AVOID ?")

    # ── keyboard ────────────────────────────────────────────────────
    def on_stdin(self):
        now = time.monotonic()
        for k in read_keys():
            if k in ("ESC", "CTRL_C", "EOF"):
                self.quit.set()
                return
            if not self.ready:
                continue
            turning = self.turn_task is not None and not self.turn_task.done()
            if turning and (k == " " or k in KEYMAP):
                self.cancel_turn("SPACE" if k == " " else "drive key")
            if k in HEADING_KEYS or k in STEP_KEYS:
                self.start_turn(k)
                continue
            if k in ("m", "n"):
                self.start_range(k)
                continue
            if k in ("g", "h"):
                self.start_gap(dry_run=(k == "h"))
                continue
            if k == " ":
                self.cmd = {"x": 0.0, "y": 0.0, "z": 0.0}
                if self.posed:
                    self.start_action(next(c for c, n in self.actions.items() if n == "Pose"))
                else:
                    self.streaming = True
            elif k == "b":
                self.toggle_avoid()
            elif k in ("+", "=", "-", "_"):
                step = SPEED_STEP if k in ("+", "=") else -SPEED_STEP
                self.speed = round(max(self.speed + step, SPEED_MIN), 2)
                for axis in ("x", "y"):         # apply to a held key at once
                    if self.cmd[axis]:
                        self.cmd[axis] = self.speed if self.cmd[axis] > 0 else -self.speed
            elif k == "r":
                self.start_setting("TrotRun", self.toggle_trot)
            elif k == "l":
                self.start_setting("SpeedLevel", self.cycle_level)
            elif k in ACTION_KEYS:
                self.start_action(k)
            elif k in KEYMAP and self.posed:
                self.notify("In Pose - press i or SPACE to leave Pose before driving")
            elif k in KEYMAP:
                self.streaming = True
                axis, sign = KEYMAP[k]
                self.cmd[axis] = sign * (self.yaw if axis == "z" else self.speed)
                self.last_seen[axis] = now

    def apply_deadman(self):
        if HOLD_TIMEOUT_S is None:
            return
        now = time.monotonic()
        for axis in self.cmd:
            if self.cmd[axis] and now - self.last_seen[axis] > HOLD_TIMEOUT_S:
                self.cmd[axis] = 0.0

    # ── exact turns ─────────────────────────────────────────────────
    def cancel_turn(self, why, resume=True):
        """Stop a running 1-4 / [ ] turn so nothing else interleaves with its
        commands. resume: whether the normal velocity stream takes over (not
        for a trick, which pauses it). The cancelled task itself never touches
        self.streaming: its cleanup runs later and would undo the caller."""
        if self.turn_task and not self.turn_task.done():
            self.turn_task.cancel()
            self.robot.drive(0, 0, 0)
            self.streaming = resume
            self.notify(f"turn cancelled ({why})")

    def start_turn(self, key):
        if self.posed:
            self.notify("In Pose - press i or SPACE to leave Pose before turning")
            return
        if self.turn_task and not self.turn_task.done():
            self.notify("busy - a turn is already running (SPACE cancels it)")
            return
        if key in HEADING_KEYS:
            target, what = HEADING_KEYS[key], f"heading {HEADING_KEYS[key]:.0f}"
        else:
            target = (self.nav.heading() + STEP_KEYS[key]) % 360
            what = f"exactly 90 {'left' if STEP_KEYS[key] < 0 else 'right'} (to {target:.1f})"
        self.cmd = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.streaming = False                    # the turn sends its own commands
        self.turn_task = asyncio.ensure_future(self.run_turn(target, what))

    async def run_turn(self, target, what):
        t0, h0 = time.monotonic(), self.nav.heading()
        self.notify(f"TURN {what}  from {h0:.1f}")
        try:
            err, tries = await self.nav.turn_to(target, progress=lambda m: self.notify("     " + m))
            self.notify(f"TURN done: heading {self.nav.heading():.1f} (target {target:.1f}, error {err:+.1f} deg, "
                        f"{tries} turn pass{'es' if tries != 1 else ''}, {time.monotonic() - t0:.1f} s)")
        except asyncio.CancelledError:
            self.robot.drive(0, 0, 0)
            raise                                 # cancel_turn() already set self.streaming
        except (RuntimeError, TelemetryLost) as e:
            self.robot.drive(0, 0, 0)
            self.notify(f"TURN aborted: {e}")
        except QuitRequested:
            return
        self.streaming = True                     # finished or aborted: back to the keys

    # ── G: pass the gap ahead (uses the turn_task slot so SPACE / drive keys cancel it)
    def start_gap(self, dry_run=False):
        if self.posed:
            self.notify("In Pose - press i or SPACE to leave Pose first")
            return
        if self.turn_task and not self.turn_task.done():
            self.notify("busy - a turn or gap pass is already running (SPACE cancels it)")
            return
        self.cmd = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.streaming = False
        self.turn_task = asyncio.ensure_future(self.run_gap(dry_run))

    async def run_gap(self, dry_run=False):
        try:
            await self.ensure_lidar()
            r = await GapPass(self.nav, self.ranger, self.robot).run(0.0, progress=self.notify, dry_run=dry_run)
            self.notify(f"PASS {r['result'].upper()}: {r['reason']}  (opening {r.get('width_m')} m, "
                        f"start offset {r.get('start_offset_m')} m, closest side {r.get('min_side_clearance_m')} m)")
            if dry_run:
                self.streaming = True
                return
            Path("runs").mkdir(exist_ok=True)
            with (Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-gappass.json")).open("w") as f:
                json.dump({"avoid": self.robot.avoid_on, **r}, f)
        except asyncio.CancelledError:
            self.robot.drive(0, 0, 0)
            raise
        except (RangingUnavailable, RuntimeError, TelemetryLost) as e:
            self.robot.drive(0, 0, 0)
            self.notify(f"PASS aborted: {e}")
        except QuitRequested:
            return
        self.streaming = True

    async def ensure_lidar(self):
        if not self.lidar_on:
            self.lidar_on = True
            self.robot.start_lidar(lambda pts, meta: self.ranger.on_lidar(pts, meta.get("resolution") or 0.05))
            self.notify("lidar on - waiting for the first scan...")
            end = time.monotonic() + LIDAR_WAIT_S
            while self.ranger.msgs == 0 and time.monotonic() < end:
                await asyncio.sleep(0.1)

    # ── lidar: M sweep, N nearest ───────────────────────────────────
    def start_range(self, key):
        if self.range_task and not self.range_task.done():
            return
        self.range_task = asyncio.ensure_future(self.run_range(key))

    async def run_range(self, key):
        if not self.lidar_on:
            self.lidar_on = True
            self.robot.start_lidar(lambda pts, meta: self.ranger.on_lidar(pts, meta.get("resolution") or 0.05))
            self.notify("lidar on - waiting for the first scan...")
            end = time.monotonic() + LIDAR_WAIT_S
            while self.ranger.msgs == 0 and time.monotonic() < end:
                await asyncio.sleep(0.1)
        try:
            snap = self.ranger.snapshot()
        except RangingUnavailable as e:
            self.notify(f"lidar unavailable: {e}")
            return
        h = self.nav.heading()
        if key == "n":
            near = snap.nearest_obstacle()
            if near is None:
                self.notify("NEAREST: nothing in lidar range")
            else:
                b = -near[0]                          # ranging is + = left; print + = right
                self.notify(f"NEAREST: {near[1]:.2f} m at {abs(b):.0f} deg {'right' if b > 0 else 'left' if b < 0 else 'ahead'}"
                            f"  (absolute heading {(h + b) % 360:.0f})")
            return
        sweep = {round(-k) % 360: v for k, v in snap.ranges(SWEEP_STEP_DEG).items()}   # + = right
        names = {0: "ahead", 90: "right", 180: "behind", 270: "left"}
        cells = [f"{names.get(b, f'{b if b <= 180 else b - 360:+d}'):>6} {('  -  ' if v is None else f'{v:4.2f}m')}"
                 for b, v in sorted(sweep.items())]
        self.notify(f"RANGES from body centre, {SWEEP_STEP_DEG} deg sectors, + = right "
                    f"(heading {h:.0f}; '-' = nothing in lidar range; behind = memory only):")
        for i in range(0, len(cells), 6):
            self.notify("   " + "   ".join(cells[i:i + 6]))

    # ── avoidance toggle ────────────────────────────────────────────
    def toggle_avoid(self):
        if self.avoid_task and not self.avoid_task.done():
            self.notify("[b] busy - avoidance switch still waiting for a reply")
            return
        self.cancel_turn("avoidance switch changes the velocity path")
        target = not bool(self.robot.avoid_on)
        self.avoid_task = asyncio.ensure_future(self.switch_avoid(target))

    async def switch_avoid(self, enable):
        # Stop before changing the velocity path so nothing is left latched.
        self.cmd = {"x": 0.0, "y": 0.0, "z": 0.0}
        if self.robot.connected:
            self.robot.drive(0.0, 0.0, 0.0)
        try:
            state, code = await self.robot.set_avoid(enable)
        except QuitRequested:
            return
        except asyncio.TimeoutError:
            self.notify(f"Avoidance {'ON' if enable else 'OFF'} -> no reply; state unknown")
            self.robot.avoid_on = None
            return
        ok = state == enable
        self.notify(f"Avoidance {'ON' if enable else 'OFF'} -> code {code}, "
                    f"now {self.avoid_label()} (path: {self.robot.path_name()})"
                    + ("" if ok else "  ** did not take - see RUNBOOK **"))

    # ── run / speed level ───────────────────────────────────────────
    def start_setting(self, label, fn):
        if self.setting_task and not self.setting_task.done():
            self.notify(f"[{label}] busy - previous setting still waiting for a reply")
            return
        self.setting_task = asyncio.ensure_future(self.run_setting(label, fn))

    async def run_setting(self, label, fn):
        try:
            await fn()
        except QuitRequested:
            pass
        except asyncio.TimeoutError:
            self.notify(f"{label} -> no reply in {robotmod.REQUEST_TIMEOUT_S}s")

    async def toggle_trot(self):
        target = not self.trot
        code, _ = await self.robot.sport_mcf("TrotRun", {"data": target})
        if code == 0:
            self.trot = target
        self.notify(f"TrotRun {'on' if target else 'off'} (api {SPORT_CMD_MCF['TrotRun']}) -> code {code}"
                    + ("" if code == 0 else "  (rejected - likely not on this firmware/mode)"))

    async def cycle_level(self):
        cur = self.level if self.level in SPEED_LEVELS else SPEED_LEVELS[0]
        target = SPEED_LEVELS[(SPEED_LEVELS.index(cur) + 1) % len(SPEED_LEVELS)]
        code = await self.robot.sport("SpeedLevel", {"data": target})
        if code == 0:
            self.level = target
        self.notify(f"SpeedLevel {target} (api {SPORT_CMD['SpeedLevel']}) -> code {code}"
                    + ("" if code == 0 else "  (rejected)"))

    async def read_level(self):
        try:
            code, data = await self.robot.request(robotmod.SPORT_TOPIC,
                                                  SPORT_CMD["GetSpeedLevel"], timeout=3)
            if code == 0 and data:
                self.level = json.loads(data).get("data")
        except QuitRequested:
            raise
        except Exception:
            self.level = None

    # ── tricks ──────────────────────────────────────────────────────
    def start_action(self, key):
        if key in self.missing:
            self.notify(f"[{key}] {self.missing[key]} is not in SPORT_CMD - key disabled")
            return
        if self.action_task and not self.action_task.done():
            self.notify(f"[{key}] busy - previous command still waiting for a reply")
            return
        self.cancel_turn("trick", resume=False)
        name = self.actions[key]
        if name == "Pose" and self.posed:
            label, call, param = "Pose off (StopMove)", "StopMove", None
        else:
            label, call, param = name, name, ACTION_PARAMS.get(name)
        self.cmd = {"x": 0.0, "y": 0.0, "z": 0.0}
        self.streaming = False
        self.action_task = asyncio.ensure_future(self.run_action(name, label, call, param))

    async def run_action(self, name, label, call, param):
        self.notify(f"{label} (api {SPORT_CMD[call]}) sent...")
        try:
            code = await self.robot.sport(call, param)
        except QuitRequested:
            return
        except asyncio.TimeoutError:
            self.notify(f"{label} -> no reply in {robotmod.REQUEST_TIMEOUT_S}s")
            return
        self.notify(f"{label} -> code {code}" + ("" if code == 0 else
                    "  (non-zero: rejected - likely not supported in this mode/firmware)"))
        if name == "Pose" and code == 0:
            self.posed = call != "StopMove"
            if not self.posed:
                self.streaming = True

    # ── main ────────────────────────────────────────────────────────
    async def drive_loop(self):
        while not self.quit.is_set():
            self.apply_deadman()
            x, y, z = self.cmd["x"], self.cmd["y"], self.cmd["z"]
            turning = self.turn_task is not None and not self.turn_task.done()
            if self.streaming:
                self.robot.drive(x, y, z)
                motion = f"x={x:+.2f}  y={y:+.2f}  yaw={z:+.2f}"
            elif turning:
                motion = "TURNING - SPACE or a drive key cancels"
            else:
                motion = ("POSE - i/SPACE to exit" if self.posed
                          else "TRICK - drive paused; drive key or SPACE resumes")
            lvl = "?" if self.level is None else self.level
            hdg = f"{self.nav.heading():.0f}" if self.nav.imu_ok() else "?"
            line = (f"[{self.avoid_label()} | spd {self.speed:.1f} | lvl {lvl} | "
                    f"RUN {'on' if self.trot else 'off'} | hdg {hdg}] {motion}")
            if line != self.last_line:
                sys.stdout.write("\r\033[K" + line)
                sys.stdout.flush()
                self.last_line = line
            try:
                await asyncio.wait_for(self.quit.wait(), 1.0 / self.robot.rate_hz())
            except asyncio.TimeoutError:
                pass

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
            mode = await self.robot.motion_mode()
            print(f"Motion mode: {mode or '(no answer - normal on newer MCF firmware)'}")
            want = avoid_requested() if AVOID_AT_START is None else AVOID_AT_START
            await self.switch_avoid(want)
            try:
                code = await self.robot.sport("BalanceStand")
                print(f"BalanceStand -> code {code}" + ("" if code == 0 else "  (non-zero: see RUNBOOK)"))
            except asyncio.TimeoutError:
                print("BalanceStand -> no reply (continuing; see RUNBOOK)")
            await self.read_level()
            print(f"Speed level: {self.level if self.level is not None else '(no answer)'}")
            print(await self.nav.start(video=False) + "  (heading 0 = the way he faces now)")
        except QuitRequested:
            return 0

        self.ready = True
        for k, n in self.missing.items():
            print(f"Key {k.upper()}: {n} not found in SPORT_CMD - disabled")
        tricks = "  ".join(f"{k.upper()}={n}" for k, n in self.actions.items())
        print(f"\n>>> READY - W/S A/D Q/E drive, SPACE stop, B avoidance, +/- speed, "
              f"R run, L level, ESC quit, {tricks}")
        print("    1/2/3/4 heading 0/90/180/270, [ ] exact 90 left/right, M ranges, N nearest, "
              "G pass gap ahead, H measure gap only <<<")
        await self.drive_loop()
        return 0


async def amain():
    t = Teleop()
    loop = asyncio.get_running_loop()
    install_quit_handlers(loop, t.quit)
    loop.add_reader(sys.stdin.fileno(), t.on_stdin)
    try:
        return await t.run()
    finally:
        loop.remove_reader(sys.stdin.fileno())
        for task in (t.action_task, t.avoid_task, t.setting_task, t.turn_task, t.range_task):
            if task and not task.done():
                task.cancel()
        await t.robot.shutdown()


if __name__ == "__main__":
    run_app(amain)
