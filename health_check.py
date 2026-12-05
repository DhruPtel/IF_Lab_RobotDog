#!/usr/bin/env python3
"""Read-only health check. Sends NO motion commands and leaves avoidance as it found it.

Tests the two things sensors_probe.py doesn't: the request/response path of
each service the scripts depend on, and whether telemetry keeps streaming.

  ./run.sh check

PASS on every line = safe to run four / agent / avoidtest / drive.
The usual failure is the obstacle-avoidance service going silent while sport
commands still answer; the fix is a power-cycle of the dog.
"""
import asyncio
import json
import sys
import time

import robot as R
from robot import OBSTACLES_AVOID_API, RTC_TOPIC, SPORT_CMD, ConnectFailed, QuitRequested, Robot

LISTEN_S = 10


async def ask(r, label, topic, api_id, parameter=None, data_out=None):
    """One request -> PASS/FAIL line. data_out (a list) receives the reply data."""
    t = time.monotonic()
    try:
        code, data = await r.request(topic, api_id, parameter, interruptible=False, timeout=5)
    except asyncio.TimeoutError:
        print(f"FAIL  {label:<38} NO REPLY within 5 s")
        return False
    except Exception as e:                       # e.g. "Data channel is not open" after a drop
        print(f"FAIL  {label:<38} {type(e).__name__}: {e}")
        return False
    ok = code == 0
    print(f"{'PASS' if ok else 'FAIL'}  {label:<38} reply {time.monotonic() - t:4.2f}s  code {code}  {data[:60]}")
    if data_out is not None:
        data_out.append(data)
    return ok


def avoid_state(data):
    try:
        return json.loads(data[-1]).get("enable") if data else None
    except Exception:
        return None


async def main():
    r = Robot(asyncio.Event())
    counts = {"sportmodestate": 0, "robot_pose": 0, "multiplestate": 0}
    ms = {}
    try:
        await r.connect()
    except (ConnectFailed, QuitRequested) as e:
        print(e)
        return 1
    results = []
    try:
        r.subscribe(RTC_TOPIC["LF_SPORT_MOD_STATE"], lambda m: counts.__setitem__("sportmodestate", counts["sportmodestate"] + 1))
        r.subscribe(RTC_TOPIC["ROBOTODOM"], lambda m: counts.__setitem__("robot_pose", counts["robot_pose"] + 1))
        bat = {}
        r.subscribe(RTC_TOPIC["LOW_STATE"], lambda m: bat.__setitem__("soc", (m.get("data") or {}).get("bms_state", {}).get("soc")))

        def on_ms(m):
            counts["multiplestate"] += 1
            d = m.get("data")
            ms.update(json.loads(d) if isinstance(d, str) else (d or {}))
        r.subscribe(RTC_TOPIC["MULTIPLE_STATE"], on_ms)

        results.append(await ask(r, "sport GetSpeedLevel (1026)", R.SPORT_TOPIC, SPORT_CMD["GetSpeedLevel"]))
        results.append(await ask(r, "motion_switcher query (1001)", RTC_TOPIC["MOTION_SWITCHER"], 1001))
        # Avoidance: read the state, then SET it to that same value (tests the set path
        # without changing the dog), then read it back. No reply on the first read ->
        # set OFF, the project default. Never leave it ON behind the user's back.
        got = []
        results.append(await ask(r, "obstacle avoidance SWITCH_GET (1002)", R.AVOID_TOPIC,
                                 OBSTACLES_AVOID_API["SWITCH_GET"], data_out=got))
        before = avoid_state(got)
        keep = bool(before) if before is not None else False
        results.append(await ask(r, f"obstacle avoidance SWITCH_SET {'on' if keep else 'off'} (1001)",
                                 R.AVOID_TOPIC, OBSTACLES_AVOID_API["SWITCH_SET"], {"enable": keep}))
        got = []
        results.append(await ask(r, "obstacle avoidance SWITCH_GET again", R.AVOID_TOPIC,
                                 OBSTACLES_AVOID_API["SWITCH_GET"], data_out=got))
        after = avoid_state(got)
        print(f"{'info':4}  avoidance was {before}, left {after}"
              + ("" if after == keep else "  <- NOT what was set"))

        r.conn.video.switchVideoChannel(True)
        for k in counts:
            counts[k] = 0                       # count only the listen window
        f0 = r.frames
        await asyncio.sleep(LISTEN_S)
        rates = {k: v / LISTEN_S for k, v in counts.items()}
        for name, floor in (("sportmodestate", 10), ("robot_pose", 10)):
            ok = rates[name] >= floor
            results.append(ok)
            print(f"{'PASS' if ok else 'FAIL'}  telemetry {name:<28} {rates[name]:5.1f}/s (need >= {floor})")
        cam = (r.frames - f0) / LISTEN_S
        results.append(cam >= 5)
        print(f"{'PASS' if cam >= 5 else 'FAIL'}  camera frames{'':<25} {cam:5.1f}/s"
              + (f"  {r.frame.width}x{r.frame.height}" if r.frame is not None else ""))
        print(f"{'info':4}  battery {bat.get('soc', '?')}%  (rt/lf/lowstate)")
        avoid_field = "obstaclesAvoidSwitch" in ms
        print(f"{'info':4}  multiplestate fields: {sorted(ms)}"
              + ("" if avoid_field else "   <- no obstaclesAvoidSwitch: avoidance service likely down"))
    finally:
        await r.close()                         # video off, pump stopped, then peer closed
    ok = all(results)
    print("\nRESULT:", "ALL PASS - ready to move" if ok else
          "FAIL - don't run motion scripts. If only obstacle avoidance failed: power-cycle the dog, wait for it to boot, re-run this check.")
    return 0 if ok else 1


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except KeyboardInterrupt:
        sys.exit(130)
