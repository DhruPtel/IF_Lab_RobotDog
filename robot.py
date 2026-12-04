"""Shared Go2 plumbing for every script: connection (--mode/--ip/.env), sport
calls, obstacle avoidance (--avoid flag), velocity routing, the single video
frame pump, optional lidar stream, raw-terminal keyboard.

Velocity routing (see drive()):
  avoidance OFF (or unknown)  -> sport Move, api 1008 on rt/api/sport/request
  avoidance ON, path "joystick" -> rt/wirelesscontroller {"lx","ly","rx","ry","keys"}
        This is the path examples/.../obstacles_avoid/obstacles_avoid.py
        uses, and its docstring says the avoidance service intercepts and
        filters it. Values are stick deflection (-1..1), NOT m/s.
  avoidance ON, path "api"    -> OBSTACLES_AVOID MOVE api 1003
        {"x","y","yaw","mode":0}, no-reply, after USE_REMOTE_COMMAND_FROM_API
        (1004) true. Documented in constants.py but not exercised by any
        library example - try it on the dog before trusting it.
"""
import asyncio
import json
import os
import random
import sys
import termios
import time

from unitree_webrtc_connect import (
    AesKeyRejectedError,
    AesKeyRequiredError,
    LocalSignalingPortError,
    RobotBusyError,
    UnitreeWebRTCConnection,
    WebRTCConnectionMethod,
)
from unitree_webrtc_connect.constants import (
    OBSTACLES_AVOID_API,
    RTC_TOPIC,
    SPORT_CMD,
    SPORT_CMD_MCF,
)

from envfile import load_env

# ─── Configuration ───────────────────────────────────────────────────
AVOID_DRIVE_PATH = "joystick"   # "joystick" (library-demonstrated) or "api"
SPORT_RATE_HZ = 10              # sport Move / avoid-api Move publish rate
JOYSTICK_RATE_HZ = 50           # obstacles_avoid example publishes at 50 Hz
CONNECT_TIMEOUT_S = 30
REQUEST_TIMEOUT_S = 5
PUMP_STOP_S = 2.0               # wait this long for the frame pump to exit on close
# No speed caps here: callers pass their own SPEED/YAW. The only clamp left is
# the joystick path's [-1, 1], which is the physical stick range, not a cap.
# ─────────────────────────────────────────────────────────────────────

SPORT_TOPIC = RTC_TOPIC["SPORT_MOD"]
AVOID_TOPIC = RTC_TOPIC["OBSTACLES_AVOID"]
JOY_TOPIC = RTC_TOPIC["WIRELESS_CONTROLLER"]


class QuitRequested(Exception):
    pass


class RequestTimeout(asyncio.TimeoutError):
    """A request/response call got no reply. str() names the request."""


class ConnectFailed(Exception):
    def __init__(self, tag, detail, hint):
        super().__init__(f"ERROR {tag}: {detail}\n  -> {hint}")


def clamp(v, lim):
    return max(-lim, min(lim, v))


def avoid_requested():
    """True if --avoid is on the command line. Obstacle avoidance is OFF by
    default; scripts never refuse to start over it."""
    import argparse
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--avoid", action="store_true")
    args, _ = p.parse_known_args()
    return args.avoid


def conn_target():
    """(mode, ip) for the connection. Precedence: --mode/--ip on the command
    line, then UNITREE_MODE/UNITREE_IP in the environment, then .env.
    mode "ap" -> LocalAP (dog hotspot), "sta" -> LocalSTA with ip=UNITREE_IP.
    Default mode is "ap"."""
    import argparse
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--mode", choices=("ap", "sta"))
    p.add_argument("--ip")
    args, _ = p.parse_known_args()
    env = load_env()
    mode = (args.mode or os.environ.get("UNITREE_MODE") or env.get("UNITREE_MODE") or "ap").lower()
    ip = args.ip or os.environ.get("UNITREE_IP") or env.get("UNITREE_IP")
    if mode not in ("ap", "sta"):
        raise ConnectFailed("BAD_MODE", f"UNITREE_MODE={mode!r}", "Use ap or sta.")
    if mode == "sta" and not ip:
        raise ConnectFailed("NO_IP", "sta mode needs an IP",
                            "Set UNITREE_IP in .env or pass --ip <addr>.")
    return mode, ip


def status_code(resp):
    return resp.get("data", {}).get("header", {}).get("status", {}).get("code", -1)


class Robot:
    def __init__(self, quit_event: asyncio.Event):
        self.quit = quit_event
        self.conn = None
        self.avoid_on = None            # True / False / None (unknown)
        self.api_control = False        # 1004 handover active (api path)
        # Camera: ONE frame pump, registered right after connect. The library
        # runs video callbacks one after another and each loops forever, so
        # only the first registered callback ever sees frames. Everything
        # reads self.frame instead of registering its own callback.
        self.frame = None               # latest av.VideoFrame
        self.frame_t = None             # wall-clock time it arrived
        self.frames = 0                 # frames received this connection
        self._pump_task = None          # our own task reading the video track
        self._pump_stop = False
        self.lidar_cb = None            # set by start_lidar()

    # ── plumbing ────────────────────────────────────────────────────
    async def until_quit(self, coro, timeout):
        """Await coro; raise QuitRequested on ESC/Ctrl+C, TimeoutError on timeout."""
        task = asyncio.ensure_future(coro)
        waiter = asyncio.ensure_future(self.quit.wait())
        done, _ = await asyncio.wait({task, waiter}, timeout=timeout,
                                     return_when=asyncio.FIRST_COMPLETED)
        waiter.cancel()
        if task in done:
            return task.result()
        task.cancel()
        if self.quit.is_set():
            raise QuitRequested()
        raise asyncio.TimeoutError()

    @property
    def connected(self):
        return self.conn is not None and getattr(self.conn, "isConnected", False)

    async def connect(self):
        mode, ip = conn_target()
        key = load_env().get("UNITREE_AES_128_KEY") or None
        target = "192.168.12.1 (dog hotspot)" if mode == "ap" else ip
        print(f"Mode: {mode}  Target: {target}  "
              f"AES key: {'from .env' if key else 'not set'}  (ESC/Ctrl+C aborts)")
        if mode == "ap":
            self.conn = UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalAP,
                                                aes_128_key=key)
        else:
            self.conn = UnitreeWebRTCConnection(WebRTCConnectionMethod.LocalSTA,
                                                ip=ip, aes_128_key=key)
        try:
            await self.until_quit(self.conn.connect(), CONNECT_TIMEOUT_S)
        except QuitRequested:
            raise
        except AesKeyRequiredError as e:
            raise ConnectFailed("AES_KEY_REQUIRED", e, "Firmware wants the per-device key; see RUNBOOK.")
        except AesKeyRejectedError as e:
            raise ConnectFailed("AES_KEY_REJECTED", e, "UNITREE_AES_128_KEY in .env is wrong for this robot.")
        except RobotBusyError as e:
            raise ConnectFailed("ROBOT_BUSY", e, "Close the Unitree app on every phone, then retry.")
        except LocalSignalingPortError as e:
            raise ConnectFailed("SIGNALING_UNREACHABLE", e,
                                "Are you joined to the GO2-xxxx wifi?" if mode == "ap" else
                                f"Is the dog on this network at {ip}? Its IP may have changed.")
        except asyncio.TimeoutError:
            raise ConnectFailed("TIMEOUT", f"no connection after {CONNECT_TIMEOUT_S}s",
                                "Check the GO2 wifi; power-cycle the dog if it persists.")
        except Exception as e:
            raise ConnectFailed(type(e).__name__, e, "Connection failed; see RUNBOOK.")
        self.conn.video.add_track_callback(self._frame_pump)

    async def _frame_pump(self, track):
        """The library's video callback. It must not return while the track is
        live (later callbacks never run anyway), so it hands the read loop to a
        task we own and waits for it. close() stops that task and awaits it
        BEFORE the peer connection closes; previously the loop was still
        inside track.recv() when pc.close() ran, the library logged
        "Error in callback Robot._frame_pump", and the teardown didn't finish
        cleanly."""
        self._pump_task = asyncio.ensure_future(self._pump_loop(track))
        try:
            await asyncio.wait({self._pump_task})    # never raises on the child
        except asyncio.CancelledError:
            self._pump_task.cancel()                 # library tore the track down

    async def _pump_loop(self, track):
        try:
            while not self._pump_stop:
                self.frame = await track.recv()
                self.frame_t = time.time()
                self.frames += 1
        except (Exception, asyncio.CancelledError):
            return              # stopped by close(), or the track ended

    async def stop_pump(self):
        """Stop the frame pump and wait for it to exit. Safe to call twice."""
        self._pump_stop = True
        task = self._pump_task
        if task is not None and not task.done():
            task.cancel()
            await asyncio.wait({task}, timeout=PUMP_STOP_S)

    async def close(self):
        """Read-only teardown (no StopMove): video off, pump stopped and
        awaited, then the peer connection closed. Every script ends here."""
        if self.conn is None:
            return
        if self.connected:
            try:
                self.conn.video.switchVideoChannel(False)
            except Exception:
                pass
        await self.stop_pump()
        try:
            await self.conn.disconnect()
        except Exception as e:
            print(f"disconnect: {type(e).__name__}: {e}")

    def start_lidar(self, callback):
        """Lidar voxel map on, decoded with the native (numpy) decoder.
        callback(points Nx3 ndarray in the odom frame, meta dict). Same
        sequence as sensors_probe.py / the library's lidar_stream example."""
        self.lidar_cb = callback
        dc = self.conn.datachannel
        asyncio.ensure_future(dc.disableTrafficSaving(True))
        dc.set_decoder(decoder_type="native")
        dc.pub_sub.publish_without_callback(RTC_TOPIC["ULIDAR_SWITCH"], "on")

        def on_lidar(message):
            try:
                d = message["data"]
                pts = d["data"]["points"]
                callback(pts, {k: d.get(k) for k in ("frame_id", "origin", "resolution", "stamp")})
            except Exception:
                pass
        self.subscribe(RTC_TOPIC["ULIDAR_ARRAY"], on_lidar)

    async def start_video(self, warmup_s=8.0):
        """Turn the video channel on and wait up to warmup_s for frames.
        Returns frames received (0 = camera not delivering)."""
        self.conn.video.switchVideoChannel(True)
        end = time.monotonic() + warmup_s
        while time.monotonic() < end and self.frames < 3:
            await self.until_quit(asyncio.sleep(0.1), None)
        return self.frames

    async def request(self, topic, api_id, parameter=None, interruptible=True,
                      timeout=REQUEST_TIMEOUT_S):
        """Request/response call as in the examples. Returns (code, data_str)."""
        payload = {"api_id": api_id}
        if parameter is not None:
            payload["parameter"] = parameter
        coro = self.conn.datachannel.pub_sub.publish_request_new(topic, payload)
        try:
            if interruptible:
                resp = await self.until_quit(coro, timeout)
            else:
                resp = await asyncio.wait_for(coro, timeout)
        except asyncio.TimeoutError:
            raise RequestTimeout(f"{topic} api {api_id} - no reply within {timeout}s") from None
        return status_code(resp), resp.get("data", {}).get("data", "")

    def _noreply(self, topic, api_id, parameter):
        """Fire-and-forget, same wire shape as sportmode_mcf.call_no_reply."""
        self.conn.datachannel.pub_sub.publish_without_callback(topic, {
            "header": {
                "identity": {
                    "id": int(time.time() * 1000) % 2147483648 + random.randint(0, 1000),
                    "api_id": api_id,
                },
                "policy": {"priority": 0, "noreply": True},
            },
            "parameter": json.dumps(parameter),
            "binary": [],
        })

    def subscribe(self, topic, callback):
        self.conn.datachannel.pub_sub.subscribe(topic, callback)

    # ── sport ───────────────────────────────────────────────────────
    async def sport(self, name, parameter=None, interruptible=True):
        code, _ = await self.request(SPORT_TOPIC, SPORT_CMD[name], parameter,
                                     interruptible=interruptible)
        return code

    async def sport_mcf(self, name, parameter=None):
        """For MCF-only commands (e.g. TrotRun 1062). Returns (code, data_str)."""
        return await self.request(SPORT_TOPIC, SPORT_CMD_MCF[name], parameter)

    async def motion_mode(self):
        """Read-only motion_switcher query; None if the firmware doesn't answer."""
        try:
            code, data = await self.request(RTC_TOPIC["MOTION_SWITCHER"], 1001, timeout=3)
            return json.loads(data).get("name") if code == 0 and data else None
        except QuitRequested:
            raise
        except Exception:
            return None

    # ── obstacle avoidance ──────────────────────────────────────────
    async def get_avoid(self):
        code, data = await self.request(AVOID_TOPIC, OBSTACLES_AVOID_API["SWITCH_GET"])
        if code == 0 and data:
            try:
                return json.loads(data).get("enable")
            except Exception:
                pass
        return None

    async def apply_avoid(self, want: bool):
        """Put avoidance in the requested state at startup and return a status
        line. Never refuses: if the service doesn't answer, say so and carry
        on (the drive path falls back to sport Move when the state is unknown)."""
        try:
            state, code = await self.set_avoid(want)
        except asyncio.TimeoutError as e:
            self.avoid_on = None
            return (f"AVOID {'ON' if want else 'OFF'} requested - NO REPLY ({e}); continuing, "
                    f"path {self.path_name()}")
        ok = state is want
        return (f"AVOID {'ON' if state else ('OFF' if state is False else '?')}"
                f"{'' if ok else f' (asked {want}, code {code}) - continuing anyway'}"
                f"  (path {self.path_name()})")

    async def set_avoid(self, enable: bool):
        """Switch avoidance, then read it back. Returns (state, set_code)."""
        code, _ = await self.request(AVOID_TOPIC, OBSTACLES_AVOID_API["SWITCH_SET"],
                                     {"enable": enable})
        try:
            state = await self.get_avoid()
        except asyncio.TimeoutError:
            state = None
        if state is None and code == 0:
            state = enable          # set accepted but no readback
        self.avoid_on = state
        if AVOID_DRIVE_PATH == "api":
            await self.set_api_control(bool(state))
        return state, code

    async def set_api_control(self, on: bool):
        if on == self.api_control:
            return
        code, _ = await self.request(
            AVOID_TOPIC, OBSTACLES_AVOID_API["USE_REMOTE_COMMAND_FROM_API"],
            {"is_remote_commands_from_api": on}, interruptible=False)
        self.api_control = on and code == 0

    # ── velocity ────────────────────────────────────────────────────
    def path_name(self):
        if self.avoid_on:
            return "avoid-joystick" if AVOID_DRIVE_PATH == "joystick" else "avoid-api"
        return "sport-move"

    def rate_hz(self):
        return JOYSTICK_RATE_HZ if self.path_name() == "avoid-joystick" else SPORT_RATE_HZ

    def drive(self, x, y, z):
        """x fwd m/s, y left m/s, z yaw-left rad/s; routed per avoidance state."""
        path = self.path_name()
        if path == "avoid-joystick":
            # ly+ = forward, lx+ = strafe right (obstacles_avoid example).
            # rx+ = turn RIGHT on this dog - measured 2026-11-13 from IMU yaw
            # vs odometry over 23 turns; the example's "rx+ = turn left"
            # label is wrong. z is yaw-left, so rx = -z.
            # Stick deflection, clamped to [-1, 1].
            self.conn.datachannel.pub_sub.publish_without_callback(JOY_TOPIC, {
                "lx": clamp(-y, 1.0), "ly": clamp(x, 1.0),
                "rx": clamp(-z, 1.0), "ry": 0.0, "keys": 0})
        elif path == "avoid-api":
            self._noreply(AVOID_TOPIC, OBSTACLES_AVOID_API["MOVE"],
                          {"x": x, "y": y, "yaw": z, "mode": 0})
        else:
            self._noreply(SPORT_TOPIC, SPORT_CMD["Move"], {"x": x, "y": y, "z": z})

    async def shutdown(self):
        """Zero velocity on every path, StopMove, release API control, disconnect."""
        if self.conn is None:
            return
        if self.connected:
            print("\nStopping...")
            try:
                self.drive(0.0, 0.0, 0.0)
                if self.avoid_on:           # also zero the sport path
                    self._noreply(SPORT_TOPIC, SPORT_CMD["Move"], {"x": 0, "y": 0, "z": 0})
                code = await self.sport("StopMove", interruptible=False)
                print(f"StopMove -> code {code}")
            except Exception as e:
                print(f"StopMove failed ({type(e).__name__}: {e}) - use the remote if he's still moving")
            try:
                await self.set_api_control(False)
            except Exception:
                pass
        await self.close()


# ─── keyboard ────────────────────────────────────────────────────────
def read_keys():
    """Read pending stdin bytes. Returns a list of tokens: 'ESC', 'CTRL_C',
    'EOF', or single lowercase characters. Arrow/function keys are dropped."""
    try:
        data = os.read(sys.stdin.fileno(), 64)
    except OSError:
        return []
    if not data:
        return ["EOF"]
    if data == b"\x1b":
        return ["ESC"]
    if data.startswith(b"\x1b"):
        return []
    return ["CTRL_C" if ch == "\x03" else ch
            for ch in data.decode(errors="ignore").lower()]


class RawTerminal:
    """No line buffering, no echo, Ctrl+C as a byte. Always restores."""

    def __enter__(self):
        if not sys.stdin.isatty():
            sys.exit("needs an interactive terminal")
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        mode = termios.tcgetattr(self.fd)
        mode[3] &= ~(termios.ICANON | termios.ECHO | termios.ISIG)
        mode[6][termios.VMIN] = 1
        mode[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSADRAIN, mode)
        return self

    def __exit__(self, *exc):
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)
        print()
        return False


async def ask_number(prompt, keys, quit_event):
    """Read a number typed in the raw terminal: digits and '.', Backspace,
    Enter. `keys` is an asyncio.Queue of read_keys() tokens. Returns a float,
    or None for Enter on an empty line. ESC/Ctrl+C -> QuitRequested."""
    buf = ""
    sys.stdout.write(f"\r\033[K{prompt}")
    sys.stdout.flush()
    while True:
        get = asyncio.ensure_future(keys.get())
        stop = asyncio.ensure_future(quit_event.wait())
        await asyncio.wait({get, stop}, return_when=asyncio.FIRST_COMPLETED)
        stop.cancel()
        if quit_event.is_set():
            get.cancel()
            raise QuitRequested()
        k = get.result()
        if k in ("\n", "\r"):
            sys.stdout.write("\n")
            try:
                return float(buf) if buf else None
            except ValueError:
                buf = ""
                sys.stdout.write(f"not a number - {prompt}")
                sys.stdout.flush()
                continue
        if k in ("\x7f", "\x08"):
            buf = buf[:-1]
        elif len(k) == 1 and (k.isdigit() or k == "."):
            buf += k
        sys.stdout.write(f"\r\033[K{prompt}{buf}")
        sys.stdout.flush()


def install_quit_handlers(loop, quit_event):
    import signal
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, quit_event.set)


def run_app(coro_factory):
    """Raw terminal + asyncio.run + guaranteed restore. Exits with rc."""
    rc = 1
    with RawTerminal():
        try:
            rc = asyncio.run(coro_factory())
        except KeyboardInterrupt:
            rc = 130
    sys.exit(rc)

