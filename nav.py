"""Shared helpers for agent.py / avoid_test.py: IMU heading, closed-loop turns,
timed driving, odometry pose, latest camera frame -> JPEG.

Heading = degrees CLOCKWISE from the yaw at start() (IMU yaw from
rt/lf/sportmodestate imu_state.rpy[2], radians, CCW positive).
Pose = rt/utlidar/robot_pose data.pose.position {x, y} (odom frame), falling
back to rt/lf/sportmodestate position[0:2] if robot_pose goes quiet.
"""
import asyncio
import base64
import io
import math
import time

from robot import RTC_TOPIC, QuitRequested

TURN_SPEED = 0.5          # turn stick deflection
TURN_TIMEOUT_S = 8        # per 90 deg of requested rotation
TURN_FALLBACK_S = 2.6     # seconds per 90 deg when there's no IMU (uncalibrated)
WRONG_WAY_DEG = 20        # abort a turn that goes this far in the wrong direction
FRAME_WIDTH = 640
STALE_S = 1.0
VIDEO_WARMUP_S = 8.0     # wait this long for the camera before the first decision
STALE_FATAL_S = 3.0      # IMU or odometry silent this long mid-run -> stop the dog
# turn_to(): precise closed-loop turns (drive.py 1-4, [ ]). The MIN/LAG values are
# first guesses - tune on the dog. turn_by() (agent, look(turn_first)) uses it too.
EXACT_TOL_DEG = 1.5      # done when the settled heading is within this of the target
EXACT_KP = 1.2           # yaw command per radian of remaining error
EXACT_MIN_Z = 0.25       # starting minimum yaw command; LEARNED upward per Nav (see turn_zmin)
EXACT_MAX_Z = 0.6
EXACT_LAG_S = 0.25       # starting value of turn_k (s): settled change after the stop / yaw rate at
                         # the stop. LEARNED per Nav each try; negative = spring-back wins over coasting
EXACT_K_RANGE = (-0.5, 1.0)
EXACT_COAST_MIN_RATE = 8.0   # deg/s: only predict coasting when he is clearly rotating (gait sway
                             # makes the rate noisy at ~1 deg)
EXACT_SETTLE_S = 1.5     # wait after stopping before re-checking. Was 0.6: on the dog (12-03) he
                         # springs back 3-5 deg toward the start while his legs settle (~1 s)
EXACT_TRIES = 8          # turn + settle + re-check cycles
EXACT_FINAL_DEG = 2.0    # still this far off after the tries: one more pulse
EXACT_STALL_S = 1.0      # under EXACT_STALL_DEG of progress in this long -> raise the minimum
EXACT_STALL_DEG = 1.5    # (above the ~1 deg gait sway, which fooled the old check)
EXACT_MIN_STEP = 0.1
EXACT_STALL_GRACE_S = 0.6   # don't judge a stall in a try's first 0.6 s (start-up lag)
EXACT_PULSE_DEG = 12.0   # below this much error, correct with a timed pulse at turn_zmin: the
                         # smallest continuous move overshoots (fake dog: ~7 deg minimum step)
EXACT_PULSE_G = 30.0     # starting turn_g: settled deg per second of pulse. LEARNED per Nav
EXACT_PULSE_MAX_S = 1.0
MAX_CHUNK_DEG = 170       # turn_by splits bigger turns so they keep their direction


class TelemetryLost(Exception):
    """IMU/odometry stopped updating mid-run. Fatal: stop rather than guess."""


def loud_telemetry(msg):
    bar = "!" * 72
    return f"\n{bar}\n!! TELEMETRY LOST - STOPPING THE DOG\n!! {msg}\n{bar}"


def wrap180(deg):
    return (deg + 180) % 360 - 180


class Nav:
    def __init__(self, robot, quit_event):
        self.robot = robot
        self.quit = quit_event
        self.yaw = None
        self.pitch = None             # IMU rpy[1], rad (logged by camdist; sign not verified)
        self.yaw_t = 0.0
        self.yaw0 = None
        self.heading_guess = 0.0      # only used without IMU
        self.turn_zmin = EXACT_MIN_Z  # turn_to's minimum yaw command, learned upward
        self.turn_k = EXACT_LAG_S     # turn_to's coast/spring-back per deg/s at the stop, learned
        self.turn_g = EXACT_PULSE_G   # turn_to's pulse gain: settled deg per s of pulse, learned
        self.pose = None
        self.pose_z = 0.0
        self.pose_q = None            # robot_pose orientation, xyzw
        self.pose_t = 0.0
        self.state_pos = None
        self.state_t = 0.0
        self.range_obstacle = None    # rt/lf/sportmodestate range_obstacle (4 floats, m)
        self.range_obstacle_t = 0.0
        self.armed = False            # set by start() once telemetry is flowing
        self.started_t = None         # when start() began listening
        # The driver keeps ONE callback per topic (a second subscribe replaces
        # the first), so anything else that wants sportmodestate - the IMU
        # recorder - hooks in here instead of subscribing itself.
        self.state_tap = None         # callable(data dict) or None
        self.battery = None           # % state of charge, rt/lf/lowstate bms_state.soc
        self.battery_t = 0.0

    # ── subscriptions ───────────────────────────────────────────────
    def _on_state(self, message):
        try:
            d = message["data"]
            self.yaw = float(d["imu_state"]["rpy"][2])
            self.pitch = float(d["imu_state"]["rpy"][1])
            self.yaw_t = time.monotonic()
            self.state_pos = (float(d["position"][0]), float(d["position"][1]))
            self.state_t = time.monotonic()
            ro = d.get("range_obstacle")
            if ro is not None:
                self.range_obstacle = [float(v) for v in ro]
                self.range_obstacle_t = self.state_t
        except Exception:
            return
        if self.state_tap is not None:
            try:
                self.state_tap(d)
            except Exception:
                pass

    def _on_low(self, message):
        try:
            self.battery = int(message["data"]["bms_state"]["soc"])
            self.battery_t = time.monotonic()
        except Exception:
            pass

    def battery_text(self):
        if self.battery is None:
            return "battery ?"
        return f"battery {self.battery}%"

    def _on_pose(self, message):
        try:
            pose = message["data"]["pose"]
            p = pose["position"]
            self.pose = (float(p["x"]), float(p["y"]))
            self.pose_z = float(p.get("z", 0.0))
            o = pose.get("orientation")
            if o:
                self.pose_q = (float(o["x"]), float(o["y"]), float(o["z"]), float(o["w"]))
            self.pose_t = time.monotonic()
        except Exception:
            pass

    # Camera frames come from the single pump in robot.Robot (see there).
    @property
    def frame(self):
        return self.robot.frame

    @property
    def frame_t(self):
        return self.robot.frame_t

    async def start(self, video=True):
        """Subscribe, turn video on and let it warm up (up to VIDEO_WARMUP_S),
        wait for IMU/pose, set heading 0. Returns a one-line status."""
        self.robot.subscribe(RTC_TOPIC["LF_SPORT_MOD_STATE"], self._on_state)
        self.robot.subscribe(RTC_TOPIC["ROBOTODOM"], self._on_pose)
        self.robot.subscribe(RTC_TOPIC["LOW_STATE"], self._on_low)
        t0 = self.started_t = time.monotonic()
        if video:
            await self.robot.start_video(VIDEO_WARMUP_S)
        for _ in range(30):
            if self.imu_ok() and self.pose_ok():
                break
            await self.pause(0.1)
        if self.imu_ok():
            self.yaw0 = self.yaw
        self.armed = self.telemetry_ok()
        if not video:
            cam = "off"
        elif self.frame is not None:
            cam = f"OK ({self.robot.frames} frames in {time.monotonic() - t0:.1f}s, {self.frame.width}x{self.frame.height})"
        else:
            cam = f"NO FRAMES after {VIDEO_WARMUP_S:.0f}s - the dog is not sending video"
        return (f"IMU {'OK' if self.imu_ok() else 'MISSING - timed turns (uncalibrated)'}, "
                f"pose {'robot_pose' if self.pose_ok() else ('sportmodestate' if self.state_pos else 'MISSING')}, "
                f"camera {cam}")

    def camera_ok(self):
        return self.frame is not None

    def telemetry_ok(self):
        """IMU yaw and a position source both fresh."""
        now = time.monotonic()
        pos_fresh = max(self.pose_t, self.state_t) > 0 and now - max(self.pose_t, self.state_t) < STALE_S
        return self.imu_ok() and pos_fresh

    def telemetry_age(self):
        """Seconds since the staler of IMU / position last updated. A source that
        never arrived counts from start(), not from 0 (= the machine's uptime,
        which record.py printed as 'TELEMETRY SILENT 183422s')."""
        now = time.monotonic()
        base = self.started_t if self.started_t is not None else now
        yaw_t = self.yaw_t or base
        pos_t = max(self.pose_t, self.state_t) or base
        return max(now - yaw_t, now - pos_t)

    def check_telemetry(self):
        """Raise TelemetryLost if armed and IMU/odometry has gone quiet."""
        if self.armed:
            age = self.telemetry_age()
            if age > STALE_FATAL_S:
                raise TelemetryLost(f"IMU/odometry (rt/lf/sportmodestate, rt/utlidar/robot_pose) "
                                    f"has not updated for {age:.1f} s")

    # ── state ───────────────────────────────────────────────────────
    def imu_ok(self):
        return self.yaw is not None and time.monotonic() - self.yaw_t < STALE_S

    def pose_ok(self):
        return self.pose is not None and time.monotonic() - self.pose_t < STALE_S

    def heading(self):
        if self.imu_ok() and self.yaw0 is not None:
            return (-math.degrees(self.yaw - self.yaw0)) % 360
        return self.heading_guess % 360

    def position(self):
        if self.pose_ok():
            return self.pose
        return self.state_pos

    def pose_source(self):
        if self.pose_ok():
            return "robot_pose"
        return "sportmodestate" if self.state_pos is not None else None

    def pose3(self):
        """((x, y, z), quaternion xyzw) in the odom frame for visualization,
        or None. Orientation from robot_pose, else from IMU yaw."""
        p = self.position()
        if p is None:
            return None
        if self.pose_ok() and self.pose_q is not None:
            return (p[0], p[1], self.pose_z), self.pose_q
        if self.yaw is None:
            return None
        return (p[0], p[1], self.pose_z), (0.0, 0.0, math.sin(self.yaw / 2), math.cos(self.yaw / 2))

    # ── motion ──────────────────────────────────────────────────────
    async def pause(self, seconds):
        """Sleep, but raise QuitRequested the moment ESC/Ctrl+C is pressed,
        and TelemetryLost if IMU/odometry went quiet (every motion loop and
        look() passes through here)."""
        self.check_telemetry()
        try:
            await asyncio.wait_for(self.quit.wait(), seconds)
            raise QuitRequested()
        except asyncio.TimeoutError:
            pass

    async def drive_for(self, x, z, seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.robot.drive(x, 0, z)
            await self.pause(1.0 / self.robot.rate_hz())
        self.robot.drive(0, 0, 0)

    async def turn_by(self, delta, trace=None):
        """Rotate `delta` degrees (positive = clockwise/right). Returns degrees
        actually turned, measured on the IMU after he has settled.

        Closed loop through turn_to() (+-EXACT_TOL_DEG): the old open loop
        stopped 5 deg short and coasted, so small turns came out far
        short (asked 10, got 2.7-4.9 on 2026-12-03). Turns over MAX_CHUNK_DEG
        are split into equal chunks so they still go the asked way round
        (turn(270) spins 270 right, not 90 left). Without IMU: timed, as before."""
        if abs(delta) <= EXACT_TOL_DEG:
            return 0.0
        if not (self.imu_ok() and self.yaw0 is not None):
            z = -TURN_SPEED if delta > 0 else TURN_SPEED      # clockwise = negative yaw
            await self.drive_for(0, z, abs(delta) / 90 * TURN_FALLBACK_S)
            self.heading_guess += delta
            return delta
        chunks = max(1, math.ceil(abs(delta) / MAX_CHUNK_DEG))
        step = delta / chunks
        turned, prev = 0.0, self.heading()
        target = prev
        for _ in range(chunks):
            target = (target + step) % 360
            try:
                await self.turn_to(target, trace=trace)
            except RuntimeError as e:                       # wrong way / IMU gone: stop, report
                self.robot.drive(0, 0, 0)
                print(f"\r\033[K!! turn_by({delta:.0f}): {e}", flush=True)
                turned += wrap180(self.heading() - prev)
                return turned
            h = self.heading()
            turned += wrap180(h - prev)
            prev = h
        return turned

    async def turn_to(self, target_deg, progress=None, trace=None):
        """Turn to an absolute heading (degrees clockwise from the start heading),
        closed loop on IMU yaw, to within EXACT_TOL_DEG. Each try: proportional
        yaw command (self.turn_zmin..EXACT_MAX_Z), stop early when he is clearly
        rotating and the rate says he'll coast onto the target, settle
        EXACT_SETTLE_S (he springs back), re-check. The minimum command is
        learned: raised when, after the start-up grace period and while still
        well short, he makes under EXACT_STALL_DEG of progress in
        EXACT_STALL_S; kept for later turns (the dog doesn't rotate at small
        commands).
        Returns (final error deg, tries); error + = still to turn clockwise.
        progress(msg) gets one line per try; trace (a list) gets
        (t, heading, yaw_cmd, phase) samples for diagnosis.
        Raises RuntimeError without IMU (no timed fallback: 'exact' needs it)."""
        if not (self.imu_ok() and self.yaw0 is not None):
            raise RuntimeError("no IMU heading")
        t0 = time.monotonic()

        def log(z, phase):
            if trace is not None:
                trace.append((round(time.monotonic() - t0, 2), round(self.heading(), 2), round(z, 3), phase))

        best = None
        for attempt in range(1, EXACT_TRIES + 1):
            err = wrap180(target_deg - self.heading())
            if abs(err) <= EXACT_TOL_DEG:
                return err, attempt - 1
            # (12-04: the old "corrections are making it worse: stop" exit left agent turns 8.3 deg
            # short on average - on the dog the error bounces with gait sway; keep correcting)
            best = abs(err) if best is None else min(best, abs(err))
            sign = 1 if err > 0 else -1
            if abs(err) < EXACT_PULSE_DEG:
                await self._pulse(err, log, progress, attempt, target_deg)
                continue
            start_err = abs(err)
            pass_t = time.monotonic()
            win_err, win_t = abs(err), pass_t + EXACT_STALL_GRACE_S
            prev_h, prev_t, rate = self.heading(), time.monotonic(), 0.0
            end = time.monotonic() + TURN_TIMEOUT_S * max(1.0, abs(err) / 90)
            while time.monotonic() < end:
                await self.pause(1.0 / self.robot.rate_hz())
                h, now = self.heading(), time.monotonic()
                if now > prev_t:
                    rate = 0.6 * rate + 0.4 * wrap180(h - prev_h) / (now - prev_t)   # deg/s, + = clockwise
                prev_h, prev_t = h, now
                err = wrap180(target_deg - h)
                if err * sign <= 0:
                    break                                   # reached or passed it
                if abs(rate) >= EXACT_COAST_MIN_RATE and (err - rate * self.turn_k) * sign <= EXACT_TOL_DEG:
                    break                                   # predicted to settle on (or past) it
                if abs(err) > start_err + WRONG_WAY_DEG:
                    self.robot.drive(0, 0, 0)
                    raise RuntimeError(f"turning the wrong way ({err:+.0f} deg left) - stopped")
                if now < pass_t + EXACT_STALL_GRACE_S:
                    win_err = abs(err)                      # start-up lag: don't judge yet
                elif now - win_t >= EXACT_STALL_S:
                    if (win_err - abs(err) < EXACT_STALL_DEG and abs(err) > 2 * EXACT_STALL_DEG
                            and self.turn_zmin < EXACT_MAX_Z):
                        self.turn_zmin = round(min(self.turn_zmin + EXACT_MIN_STEP, EXACT_MAX_Z), 2)
                    win_err, win_t = abs(err), now
                z = min(max(EXACT_KP * math.radians(abs(err)), self.turn_zmin), EXACT_MAX_Z)
                self.robot.drive(0, 0, -z if err > 0 else z)    # clockwise = negative yaw
                log(z * -sign, "turn")
            self.robot.drive(0, 0, 0)
            h_stop, rate_stop = self.heading(), rate
            settle_end = time.monotonic() + EXACT_SETTLE_S
            while time.monotonic() < settle_end:
                await self.pause(0.1)
                log(0.0, "settle")
            left = wrap180(target_deg - self.heading())
            if abs(rate_stop) >= EXACT_COAST_MIN_RATE:           # learn coast + spring-back per deg/s
                k_obs = wrap180(self.heading() - h_stop) / rate_stop
                k_obs = min(max(k_obs, EXACT_K_RANGE[0]), EXACT_K_RANGE[1])
                self.turn_k = round(0.5 * self.turn_k + 0.5 * k_obs, 3)
            if progress:
                progress(f"try {attempt}: heading {self.heading():.1f}, {left:+.1f} deg to go "
                         f"(min yaw cmd {self.turn_zmin:.2f}, coast k {self.turn_k:+.2f} s)")
        err = wrap180(target_deg - self.heading())
        if abs(err) > EXACT_FINAL_DEG:                      # one last pulse rather than stop short
            await self._pulse(err, log, progress, EXACT_TRIES + 1, target_deg)
            err = wrap180(target_deg - self.heading())
        return err, EXACT_TRIES

    async def _pulse(self, err, log, progress, attempt, target_deg):
        """One small correction: turn_zmin for |err| / turn_g seconds (at least
        one command tick), settle, learn turn_g from what he actually did."""
        tick = 1.0 / self.robot.rate_hz()
        dur = min(max(abs(err) / self.turn_g, tick), EXACT_PULSE_MAX_S)
        h0 = self.heading()
        z = -self.turn_zmin if err > 0 else self.turn_zmin
        end = time.monotonic() + dur
        while time.monotonic() < end:
            self.robot.drive(0, 0, z)
            log(z, "pulse")
            await self.pause(tick)
        self.robot.drive(0, 0, 0)
        settle_end = time.monotonic() + EXACT_SETTLE_S
        while time.monotonic() < settle_end:
            await self.pause(0.1)
            log(0.0, "settle")
        moved = wrap180(self.heading() - h0) * (1 if err > 0 else -1)   # + = in the asked direction
        if moved > 0.3:
            self.turn_g = round(min(max(0.5 * self.turn_g + 0.5 * moved / dur, 5.0), 200.0), 1)
        elif self.turn_zmin < EXACT_MAX_Z:                  # didn't rotate: the minimum is too small
            self.turn_zmin = round(min(self.turn_zmin + EXACT_MIN_STEP, EXACT_MAX_Z), 2)
        if progress:
            progress(f"try {attempt} (pulse {dur:.2f} s): heading {self.heading():.1f}, "
                     f"{wrap180(target_deg - self.heading()):+.1f} deg to go (pulse gain {self.turn_g:.0f} deg/s)")

    # ── camera ──────────────────────────────────────────────────────
    def jpeg_b64(self):
        """Latest frame as a ~640px-wide JPEG (base64), or None."""
        if self.frame is None:
            return None
        img = self.frame.to_image()
        img = img.resize((FRAME_WIDTH, round(img.height * FRAME_WIDTH / img.width)))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=80)
        return base64.standard_b64encode(buf.getvalue()).decode()
