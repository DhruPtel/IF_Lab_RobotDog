#!/usr/bin/env python3
"""Block until the dog is actually usable. Run after every power cycle.

  ./run.sh ready            (honours --mode / --ip / .env like every script)

Each attempt connects, checks every subsystem, disconnects, and rewrites ONE
status line in place:

  sig   signaling port (TCP 9991) reachable
  dc    WebRTC data channel connects
  sport sport service replies (GetSpeedLevel 1026)
  mode  motion_switcher replies (motion mode name)
  avoid obstacle-avoidance service replies (SWITCH_GET 1002 - read only)
  tel   rt/lf/sportmodestate and rt/utlidar/robot_pose both >= 10/s
  cam   camera >= 5 fps
  lidar rt/utlidar/voxel_map_compressed >= 2/s (switches the lidar stream on,
        as sensors_probe.py does - it's what --viz and avoidance use)

When one attempt passes everything it waits COOLDOWN_S (the dog answers 429
to a reconnect inside ~20 s) and then prints READY and exits 0, so the next
command connects first time. Otherwise
retry every RETRY_S seconds for up to MAX_WAIT_S, then exit 1 naming the
checks that never passed. HTTP 429 (reconnected too soon) backs off instead
of counting as a failure.

READ-ONLY: never sends a motion, stand or avoidance-switch command, and
disconnects without the StopMove the motion scripts send on exit. The only
thing it switches on is the lidar stream.
"""
import asyncio
import contextlib
import io
import logging
import socket
import sys
import time

import robot as R
from robot import OBSTACLES_AVOID_API, RTC_TOPIC, SPORT_CMD, ConnectFailed, Robot, conn_target

RETRY_S = 15            # pause between attempts
MAX_WAIT_S = 600        # give up after 10 minutes
LISTEN_S = 4            # telemetry / camera sampling window per attempt
BACKOFF_S = (20, 30, 45, 60)   # waits after successive 429s
TEL_MIN = 10.0
CAM_MIN = 5.0
LIDAR_MIN = 2.0
COOLDOWN_S = 25         # after READY: let the dog's signaling accept a new client
SIGNALING_PORTS = (9991, 8081)  # 9991 on current firmware; 8081 on old firmware

CHECKS = ("sig", "dc", "sport", "mode", "avoid", "tel", "cam", "lidar")
SHOW = CHECKS + ("bat",)         # shown, not required (battery % from rt/lf/lowstate)
OUT = sys.__stdout__


class LogTap(logging.Handler):
    """Swallow library/aiortc logging (keeps the status line clean) and note 429s."""
    def __init__(self):
        super().__init__(level=logging.DEBUG)
        self.saw_429 = False

    def emit(self, record):
        try:
            if "429" in record.getMessage():
                self.saw_429 = True
        except Exception:
            pass


def signaling_open(host, timeout=2.0):
    for port in SIGNALING_PORTS:
        try:
            with socket.create_connection((host, port), timeout=timeout):
                return True
        except OSError:
            continue
    return False


def line(text):
    OUT.write("\r\033[K" + text)
    OUT.flush()


def fmt(st):
    def f(k, v):
        return f"{k}:{v}"
    return "  ".join(f(k, st.get(k, "--")) for k in SHOW)


async def attempt(host, tap):
    """One read-only pass. Returns (status dict, passed dict, saw_429)."""
    st, ok = {}, {k: False for k in CHECKS}
    tap.saw_429 = False
    if not signaling_open(host):
        st["sig"] = "CLOSED"
        return st, ok, False
    st["sig"], ok["sig"] = "OK", True

    r = Robot(asyncio.Event())
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):        # library status prints
            try:
                await r.connect()
            except ConnectFailed as e:
                if tap.saw_429 or "429" in str(e) or "429" in buf.getvalue():
                    st["dc"] = "429"
                    return st, ok, True
                st["dc"] = "FAIL"
                return st, ok, False
            st["dc"], ok["dc"] = "OK", True

            counts = {"s": 0, "p": 0}
            r.subscribe(RTC_TOPIC["LF_SPORT_MOD_STATE"], lambda m: counts.__setitem__("s", counts["s"] + 1))
            r.subscribe(RTC_TOPIC["ROBOTODOM"], lambda m: counts.__setitem__("p", counts["p"] + 1))

            def on_low(m):
                try:
                    st["bat"] = f'{int(m["data"]["bms_state"]["soc"])}%'
                except Exception:
                    pass
            r.subscribe(RTC_TOPIC["LOW_STATE"], on_low)

            async def ask(topic, api_id):
                try:
                    return await r.request(topic, api_id, interruptible=False, timeout=5)
                except asyncio.TimeoutError:
                    return None, None
                except Exception:                    # e.g. "Data channel is not open" after a drop
                    return None, None

            code, _ = await ask(R.SPORT_TOPIC, SPORT_CMD["GetSpeedLevel"])
            st["sport"] = "OK" if code == 0 else ("NO-REPLY" if code is None else f"code{code}")
            ok["sport"] = code == 0

            code, data = await ask(RTC_TOPIC["MOTION_SWITCHER"], 1001)
            name = None
            if code == 0 and data:
                try:
                    import json
                    name = json.loads(data).get("name")
                except Exception:
                    pass
            st["mode"] = name or ("NO-REPLY" if code is None else f"code{code}")
            ok["mode"] = bool(name)

            code, data = await ask(R.AVOID_TOPIC, OBSTACLES_AVOID_API["SWITCH_GET"])
            if code == 0:
                on = '"enable":true' in (data or "").replace(" ", "")
                st["avoid"], ok["avoid"] = ("OK(on)" if on else "OK(off)"), True
            else:
                st["avoid"] = "NO-REPLY" if code is None else f"code{code}"

            counts["l"] = 0
            r.start_lidar(lambda pts, meta: counts.__setitem__("l", counts["l"] + 1))
            r.conn.video.switchVideoChannel(True)
            counts["s"] = counts["p"] = counts["l"] = 0
            f0 = r.frames
            await asyncio.sleep(LISTEN_S)
            s_rate, p_rate = counts["s"] / LISTEN_S, counts["p"] / LISTEN_S
            cam = (r.frames - f0) / LISTEN_S
            st["tel"] = f"{min(s_rate, p_rate):.0f}/s"
            ok["tel"] = s_rate >= TEL_MIN and p_rate >= TEL_MIN
            st["cam"] = f"{cam:.0f}fps"
            ok["cam"] = cam >= CAM_MIN
            l_rate = counts["l"] / LISTEN_S
            st["lidar"] = f"{l_rate:.0f}/s"
            ok["lidar"] = l_rate >= LIDAR_MIN
            for k in ("tel", "cam", "lidar"):
                if not ok[k]:
                    st[k] += "(low)"
    finally:
        with contextlib.redirect_stdout(io.StringIO()):
            try:
                await r.close()                      # NOT r.shutdown(): no StopMove
            except Exception:
                pass
    return st, ok, False


async def wait_with_countdown(prefix, seconds, what="next try in"):
    end = time.monotonic() + seconds
    while (left := end - time.monotonic()) > 0:
        line(f"{prefix}  | {what} {left:4.0f}s")
        await asyncio.sleep(min(1.0, left))


async def main():
    tap = LogTap()
    root = logging.getLogger()
    root.handlers[:] = [tap]
    root.setLevel(logging.DEBUG)
    for name in ("aioice", "aiortc", "asyncio"):
        logging.getLogger(name).setLevel(logging.WARNING)

    try:
        mode, ip = conn_target()
    except ConnectFailed as e:
        OUT.write(f"{e}\n")
        return 2
    host = "192.168.12.1" if mode == "ap" else ip
    OUT.write(f"Waiting for the dog to be ready (mode {mode}, read-only, up to {MAX_WAIT_S // 60} min). Ctrl+C to stop.\n")
    t0 = time.monotonic()
    ever = {k: False for k in CHECKS}
    n, n429, last = 0, 0, ""
    while True:
        n += 1
        elapsed = time.monotonic() - t0
        stamp = f"[{int(elapsed) // 60:02d}:{int(elapsed) % 60:02d}] try {n:<3}"
        line(f"{stamp} checking...")
        try:
            st, ok, was_429 = await attempt(host, tap)
        except Exception as e:                       # a dropped session mid-attempt: count it, retry
            st, ok, was_429 = {"sig": f"ERR {type(e).__name__}"}, {k: False for k in CHECKS}, False
        for k in CHECKS:
            ever[k] = ever[k] or ok[k]
        last = f"{stamp} {fmt(st)}"
        if all(ok.values()):
            line(last + "\n")
            await wait_with_countdown("ALL PASS - cooling down so the next connect isn't refused (429)",
                                      COOLDOWN_S, what="READY in")
            line("READY\n")
            return 0
        if time.monotonic() - t0 >= MAX_WAIT_S:
            break
        if was_429:
            wait = BACKOFF_S[min(n429, len(BACKOFF_S) - 1)]
            n429 += 1
            await wait_with_countdown(last + "  (429: backing off)", wait)
        else:
            n429 = 0
            await wait_with_countdown(last, RETRY_S)
        if time.monotonic() - t0 >= MAX_WAIT_S:
            break
    line(last + "\n")
    never = [k for k in CHECKS if not ever[k]]
    if never:
        OUT.write(f"NOT READY after {MAX_WAIT_S // 60} min. Never came up: {', '.join(never)}\n")
    else:
        OUT.write(f"NOT READY after {MAX_WAIT_S // 60} min. Every check passed at some point, "
                  f"but never all in the same attempt (last attempt shown above)\n")
    return 1


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        OUT.write("\nstopped\n")
        sys.exit(130)
