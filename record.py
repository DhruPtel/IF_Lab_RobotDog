#!/usr/bin/env python3
"""Read-only recorder + on-dog SLAM probe. Sends NO motion commands.

  ./run.sh record [--viz] [--seconds N] [--no-map]

Drive him yourself with the physical remote while this runs. It:
  1. PROBES the dog's own mapping/SLAM topics (rt/uslam/*, rt/mapping/grid_map,
     rt/lio_sam_ros2/..., rt/qt_*, rt/pctoimage_local) and the remote's
     rt/wirelesscontroller: message count, rate, and the structure of the
     first message. Report printed after PROBE_S seconds and again at the
     end; written to runs/<ts>-record.sensors/probe.json, first payloads
     to probe/<topic>.json (+ .bin for binary payloads).
  2. RECORDS camera, lidar, pose and IMU to runs/<ts>-record.sensors/
     (format: feed.Recorder) and events to runs/<ts>-record.jsonl, so
     ./run.sh viz runs/<ts>-record.jsonl replays it.
  3. At the end (ESC, Ctrl+C or --seconds): DRIFT READOUT (path length vs
     straight-line start->end, final pose) for the tape-mark test, the
     connection report (did the WebRTC session survive the whole drive while
     you used the remote?), and the map export to runs/<ts>-record.map/.

What it sends to the dog: subscriptions, video channel on, lidar stream on
(rt/utlidar/switch "on", as sensors_probe.py / ready.py do) and traffic
saving off. No BalanceStand, no Move, no StopMove, no avoidance switch.
Telemetry loss is reported, not fatal: nothing here moves the dog.
"""
import argparse
import asyncio
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from feed import LiveFeed, Recorder
from mapping import DriftTracker, VoxelMap, export_map
from nav import Nav
from robot import RTC_TOPIC, ConnectFailed, QuitRequested, Robot, install_quit_handlers, read_keys, run_app

PROBE_S = 30              # first probe report after this long
STATUS_S = 1.0            # status line refresh
STALL_WARN_S = 3.0        # telemetry silent this long -> warning line
SAMPLE_CHARS = 6000       # first payload kept as JSON, truncated

PREFIXES = ("rt/uslam/", "rt/mapping/", "rt/qt_", "rt/lio_sam", "rt/pctoimage")
PROBE_TOPICS = sorted({v for v in RTC_TOPIC.values() if v.startswith(PREFIXES)})
COMMAND_TOPICS = {"rt/uslam/client_command", "rt/qt_command"}      # listened to, never published
REMOTE_TOPIC = RTC_TOPIC["WIRELESS_CONTROLLER"]                    # does the remote's input show up here?
SLAM_POSE_TOPICS = {"rt/uslam/frontend/odom", "rt/uslam/localization/odom", "rt/lio_sam_ros2/mapping/odometry"}
GRID_TOPICS = {"rt/mapping/grid_map"}


def stamp():
    return datetime.now().isoformat(timespec="milliseconds")


def say(line):
    t = time.time()
    s = time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t % 1 * 1000):03d}"
    sys.stdout.write(f"\r\033[K{s}  {line}\n")
    sys.stdout.flush()


def structure(v, depth=0):
    """Compact, JSON-able description of a message's shape."""
    if depth > 6:
        return type(v).__name__
    if isinstance(v, dict):
        items = list(v.items())
        out = {k: structure(x, depth + 1) for k, x in items[:40]}
        if len(items) > 40:
            out["..."] = f"{len(items) - 40} more keys"
        return out
    if isinstance(v, (list, tuple)):
        if not v:
            return "list[0]"
        if isinstance(v[0], (dict, list, tuple)):
            return [f"list[{len(v)}] of:", structure(v[0], depth + 1)]
        kinds = sorted({type(x).__name__ for x in v[:50]})
        return f"list[{len(v)}] of {'/'.join(kinds)}"
    if isinstance(v, (bytes, bytearray, memoryview)):
        return f"bytes[{len(v)}]"
    if isinstance(v, np.ndarray):
        return f"ndarray{tuple(v.shape)} {v.dtype}"
    if isinstance(v, str):
        return f"str[{len(v)}]" + (f" = {v!r}" if len(v) <= 40 else "")
    if callable(v):
        return "callable"
    return type(v).__name__ + (f" = {v}" if isinstance(v, (int, float, bool)) else "")


def jsonable(v, depth=0):
    if depth > 8:
        return "..."
    if isinstance(v, dict):
        return {k: jsonable(x, depth + 1) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [jsonable(x, depth + 1) for x in v[:200]] + ([f"... {len(v) - 200} more"] if len(v) > 200 else [])
    if isinstance(v, (bytes, bytearray, memoryview)):
        return f"<bytes {len(v)}>"
    if isinstance(v, np.ndarray):
        return f"<ndarray {v.shape} {v.dtype}>"
    if isinstance(v, (str, int, float, bool)) or v is None:
        return v
    return repr(v)[:200]


def find_bytes(v, depth=0):
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v)
    if depth < 6 and isinstance(v, dict):
        for x in v.values():
            b = find_bytes(x, depth + 1)
            if b is not None:
                return b
    return None


class Probe:
    def __init__(self, folder):
        self.dir = Path(folder) / "probe"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.t0 = None
        self.stats = {t: {"count": 0, "first_s": None, "last_s": None, "structure": None}
                      for t in PROBE_TOPICS + [REMOTE_TOPIC]}

    def subscribe(self, robot):
        self.t0 = time.monotonic()
        for topic in self.stats:
            robot.subscribe(topic, lambda m, topic=topic: self.on_msg(topic, m))

    def on_msg(self, topic, msg):
        try:                                   # an exception here would land in the driver
            s = self.stats[topic]
            now = time.monotonic() - self.t0
            s["count"] += 1
            s["last_s"] = round(now, 2)
            if s["first_s"] is None:
                s["first_s"] = round(now, 2)
                s["structure"] = structure(msg)
                name = re.sub(r"[^A-Za-z0-9]+", "_", topic).strip("_")
                text = json.dumps(jsonable(msg), indent=1, default=str)
                (self.dir / f"{name}.json").write_text(text[:SAMPLE_CHARS])
                raw = find_bytes(msg)
                if raw is not None:
                    (self.dir / f"{name}.bin").write_bytes(raw)
        except Exception:
            pass

    def rate(self, s, elapsed):
        if s["count"] >= 2 and s["last_s"] and s["last_s"] > s["first_s"]:
            return (s["count"] - 1) / (s["last_s"] - s["first_s"])
        return s["count"] / max(elapsed, 1e-6)

    def report(self, label):
        elapsed = time.monotonic() - self.t0
        lines = [f"=== ON-DOG MAPPING/SLAM PROBE ({label}, {elapsed:.0f} s listening) ==="]
        for topic, s in self.stats.items():
            n = s["count"]
            tag = " (command topic, listen only)" if topic in COMMAND_TOPICS else ""
            tag = " (remote stick input?)" if topic == REMOTE_TOPIC else tag
            lines.append(f"  {'YES' if n else 'no ':3} {n:6d} msgs {self.rate(s, elapsed):6.1f}/s  {topic}{tag}")
        for topic, s in self.stats.items():
            if s["count"]:
                lines.append(f"  -- {topic} first message structure:")
                lines.append("     " + json.dumps(s["structure"], default=str)[:1500])
        pose = [t for t in SLAM_POSE_TOPICS if self.stats[t]["count"]]
        grid = [t for t in GRID_TOPICS if self.stats[t]["count"]]
        lines.append(f"  VERDICT  own SLAM pose: {'YES ' + ', '.join(pose) if pose else 'NO'}   "
                     f"grid map: {'YES ' + ', '.join(grid) if grid else 'NO'}")
        if not pose and not grid:
            lines.append("           (silence can also mean the service exists but isn't started; "
                         "this probe only listens, it never starts mapping)")
        return "\n".join(lines)

    def save(self, folder):
        elapsed = time.monotonic() - self.t0
        out = {"listened_s": round(elapsed, 1), "topics": {}}
        for topic, s in self.stats.items():
            out["topics"][topic] = {**s, "rate_hz": round(self.rate(s, elapsed), 2)}
        (Path(folder) / "probe.json").write_text(json.dumps(out, indent=2, default=str))


class Record:
    def __init__(self, seconds=None, viz=False, map_=True):
        self.seconds = seconds
        self.quit = asyncio.Event()
        self.robot = Robot(self.quit)
        self.nav = Nav(self.robot, self.quit)
        Path("runs").mkdir(exist_ok=True)
        self.log_path = Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-record.jsonl")
        self.sensors = self.log_path.with_suffix(".sensors")
        self.drift = DriftTracker()
        self.vmap = VoxelMap() if (map_ or viz) else None
        self.viz = None
        if viz:
            import viz as vizmod                  # rerun only needed with --viz
            self.viz = vizmod.Viz(self.log_path.stem, vmap=self.vmap)
            say(f"VIZ  open {self.viz.url}")
        self.feed = None
        self.probe = None
        self.t_connected = None
        self.disconnects = []
        self.stalls = []          # (start_s, length_s)
        self.ended_by = None

    def on_stdin(self):
        if any(k in ("ESC", "CTRL_C", "EOF") for k in read_keys()):
            self.quit.set()

    def log(self, **row):
        with self.log_path.open("a") as f:
            f.write(json.dumps({"t": stamp(), **row}, default=str) + "\n")

    async def watch(self):
        """Status line, stall/disconnect warnings, probe report at PROBE_S."""
        t0 = time.monotonic()
        reported = False
        stall_from = None
        was_connected = True
        while not self.quit.is_set():
            await asyncio.sleep(STATUS_S)
            el = time.monotonic() - t0
            age = self.nav.telemetry_age()
            if age > STALL_WARN_S and stall_from is None:
                stall_from = el - age
                say(f"!! TELEMETRY SILENT {age:.0f}s (no motion is sent, so recording continues)"
                    + ("" if self.robot.connected else " - WebRTC connection is DOWN"))
            elif age <= STALL_WARN_S and stall_from is not None:
                self.stalls.append((round(stall_from, 1), round(el - stall_from, 1)))
                say(f"telemetry back after {el - stall_from:.0f}s")
                stall_from = None
            if was_connected and not self.robot.connected:
                self.disconnects.append(round(el, 1))
                say("!! WebRTC CONNECTION DROPPED - if you just picked up the remote or opened the app, "
                    "it may have taken the slot")
                self.log(event="disconnect", at_s=round(el, 1))
            was_connected = self.robot.connected
            if not reported and el >= PROBE_S:
                reported = True
                print("\r\033[K" + self.probe.report(f"first {PROBE_S} s"))
                self.probe.save(self.sensors)
            s = self.drift.summary()
            path = f"path {s['path_m']:.2f} m  from start {s['displacement_m']:.2f} m" if s else "no pose yet"
            sys.stdout.write(f"\r\033[K[{int(el) // 60:02d}:{int(el) % 60:02d}] REC  {path}  "
                             f"voxels {len(self.vmap) if self.vmap is not None else '-'}  "
                             f"lidar {self.feed.lidar_msgs}  frames {self.robot.frames}"
                             f"  {'' if self.robot.connected else 'DISCONNECTED  '}ESC to stop")
            sys.stdout.flush()
            if self.seconds and el >= self.seconds:
                self.ended_by = f"--seconds {self.seconds:g} reached"
                self.quit.set()
        if stall_from is not None:
            self.stalls.append((round(stall_from, 1), round(time.monotonic() - t0 - stall_from, 1)))

    async def run(self):
        say("RECORD (read-only: no motion, no stand, no StopMove). Drive with the remote. ESC to stop.")
        try:
            await self.robot.connect()
        except QuitRequested:
            print("Aborted before connecting.")
            return 1
        except ConnectFailed as e:
            print(e)
            return 1
        self.t_connected = time.monotonic()
        self.log(event="start", script="record", sensors=str(self.sensors),
                 probe_topics=PROBE_TOPICS + [REMOTE_TOPIC])
        try:
            self.probe = Probe(self.sensors)
            self.probe.subscribe(self.robot)          # before Nav: separate topics, one callback each
            say(await self.nav.start(video=True) + f", log {self.log_path}")
            self.feed = LiveFeed(self.robot, self.nav, viz=self.viz, recorder=Recorder(self.sensors),
                                 vmap=self.vmap, drift=self.drift)
            self.feed.start(lidar=True)               # always recorded; --no-map only skips accumulation/export
            if self.viz:
                self.viz.event(time.time(), "START record (read-only)", step=0)
            print(">>> RECORDING - drive with the remote; ESC or Ctrl+C to stop <<<")
            await self.watch()
        except QuitRequested:
            pass
        return await self.finish(self.ended_by or "ESC / Ctrl+C")

    async def finish(self, why):
        held = time.monotonic() - self.t_connected
        if self.feed:
            await self.feed.stop()
        print()
        if self.probe:
            print(self.probe.report("final"))
            self.probe.save(self.sensors)
        print(self.drift.banner())
        rec = self.feed.rec.n if self.feed and self.feed.rec else {}
        moved = (self.drift.summary() or {}).get("path_m", 0.0)
        conn = ("held the whole time" if not self.disconnects
                else f"DROPPED at {', '.join(f'{d:.0f}s' for d in self.disconnects)}")
        print(f"CONNECTION  WebRTC session {conn} ({held / 60:.1f} min); pose path {moved:.2f} m; "
              f"telemetry stalls {self.stalls or 'none'}; remote topic msgs "
              f"{self.probe.stats[REMOTE_TOPIC]['count'] if self.probe else 0}")
        if moved > 0.5 and not self.disconnects:
            print("            -> the remote drove him while this session stayed connected: "
                  "the remote does NOT take the WebRTC slot.")
        print(f"RECORDED    {rec}  -> {self.sensors}/")
        map_line = None
        if self.vmap is not None:
            map_line = export_map(self.log_path.with_suffix(".map"), self.vmap, self.drift,
                                  source=str(self.log_path))
            print(map_line)
        self.log(event="end", why=why, drift=self.drift.summary(), disconnects=self.disconnects,
                 stalls=self.stalls, recorded=rec, map=map_line, held_s=round(held, 1),
                 probe={t: s["count"] for t, s in (self.probe.stats.items() if self.probe else [])})
        print(f"Replay: ./run.sh viz {self.log_path}")
        return 0


async def amain():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--mode")
    p.add_argument("--ip")                    # consumed by robot.conn_target()
    p.add_argument("--viz", action="store_true", help="live Rerun web viewer")
    p.add_argument("--seconds", type=float, help="stop after this long (default: until ESC)")
    p.add_argument("--no-map", action="store_true", help="skip lidar accumulation and the map export")
    args, _ = p.parse_known_args()
    r = Record(seconds=args.seconds, viz=args.viz, map_=not args.no_map)
    loop = asyncio.get_running_loop()
    install_quit_handlers(loop, r.quit)
    loop.add_reader(sys.stdin.fileno(), r.on_stdin)
    try:
        return await r.run()
    finally:
        await r.robot.close()                # NOT shutdown(): no StopMove, he isn't ours to stop
        if r.viz:
            r.quit.clear()
            say(f"Viewer still up at {r.viz.url} - ESC / Ctrl+C to close it.")
            await r.quit.wait()
        loop.remove_reader(sys.stdin.fileno())


if __name__ == "__main__":
    run_app(amain)
