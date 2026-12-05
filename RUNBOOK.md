# Go2 keyboard driving: runbook

> **After any power cycle, run `./run.sh ready` and wait for `READY` before anything else.**
> It's read-only: it never moves the dog. It retries every 15 s and shows one status line for the signaling port, data channel, sport reply, motion mode, obstacle-avoidance reply, telemetry rate, camera fps and lidar rate. Once all of them pass in the same attempt it waits 25 s (so your next command isn't refused with 429), prints `READY` and exits 0. After 10 minutes it exits non-zero, naming the checks that never came up. The dog can answer sport commands while its obstacle-avoidance service is down (seen on 2026-11-15), which is why `ready` still checks that service even though avoidance is now off by default.

## Before you start
- Clear the floor, **especially behind him**. He doesn't see what's behind him (NOTES.md #1), so S drives backward blind.
- Keep the physical remote in your hand. It's your real emergency stop.
- Close the Unitree app on **every** phone. The robot accepts only one connection at a time.

## Connection mode
`.env` sets the default: `UNITREE_MODE=sta` with `UNITREE_IP=172.20.10.11` (the dog and the laptop on the same network, here the iPhone hotspot). Override for one run with `./run.sh drive --mode ap` (dog's own hotspot) or `--ip <addr>`. Each script prints `Mode:` and `Target:` at startup. On the iPhone hotspot multicast discovery doesn't work. If the dog's IP changes, ask Claude to scan `172.20.10.1-14` for port 9991.

## Run it
1. Power on the dog and wait until he's fully booted.
2. Join this laptop to the **GO2-xxxx** Wi-Fi. The password is `GO2_HOTSPOT_PASSWORD` in `.env`. You'll lose internet; that's expected.
3. In a terminal:
   ```bash
   cd ~/robodog
   ./run.sh
   ```
4. Wait for this line:
   ```
   >>> READY - W/S A/D Q/E to drive, SPACE stop, ESC quit ...
   ```
   Keys pressed before READY are ignored, except ESC and Ctrl+C, which abort.
5. Drive:

   | Key | Action |
   |---|---|
   | W / S | forward / back (x, ±0.3 m/s) |
   | A / D | left / right (y, ±0.3 m/s) |
   | Q / E | turn left / right (yaw, ±0.6 rad/s) |
   | 1 / 2 / 3 / 4 | turn to heading 0 / 90 / 180 / 270, the shortest way. Heading = degrees **clockwise from where he faced when drive started**, shown as `hdg` on the status line |
   | [ / ] | turn exactly 90° left / right: closed loop on the IMU, slows near the target, settles, re-checks and corrects (up to 5 passes) to within ±1.5°. Prints each pass and the final error |
   | M | how far is everything: lidar distance in 12 sectors of 30° from the body centre (+ = right; `-` = nothing in range; behind him is memory only, since the lidar faces forward) |
   | N | nearest obstacle: distance, bearing left/right, and its absolute heading (so `1`-`4` or Q/E can point him at it) |
   | U | MoonWalk (api 1305) |
   | I | Pose on (api 1028, `{"data": true}`); press I again to leave it (StopMove) |
   | O | Dance1 (api 1022) |
   | B | obstacle avoidance on/off (starts **OFF**, or ON with `./run.sh drive --avoid`; the status line shows `[AVOID ON]`, `[AVOID OFF]` or `[AVOID ?]`) |
   | + / − | drive speed up / down by 0.1 (min 0.1, no ceiling; the joystick path saturates at 1.0). Applies right away, even to a key you're holding. Shown as `spd` on the status line. |
   | R | TrotRun on/off (api 1062, newer MCF firmware only). Shown as `RUN on/off`. |
   | L | cycle speed level −1 → 0 → 1 (api 1015). Shown as `lvl`. |
   | SPACE | stop all (also leaves Pose, cancels a 1-4 / [ ] turn; any drive key cancels it too) |
   | ESC or Ctrl+C | StopMove, disconnect, quit |

   M and N switch the lidar on at the first press (it waits up to 3 s for a scan); if the lidar service is down they say `lidar unavailable`, and a power-cycle fixes it. The exact-turn tuning (`EXACT_*` in `nav.py`) is a first guess: if turns oscillate around the target, raise `EXACT_LAG_S`; if he stalls short, `EXACT_MIN_Z` is too small (it is raised automatically, but starting closer saves time).

   While a trick or Pose is running, the stream of Move commands pauses so it doesn't cut the trick short. The status line shows `TRICK` or `POSE`. Any drive key or SPACE starts driving again. Drive keys are ignored while in Pose. A trick prints `-> code N` when the dog replies. A non-zero code means the dog rejected it, most likely because this firmware or mode doesn't support it.

   **Hold** a key to keep moving. An axis drops back to 0 about 0.6 s after you let go, which works as a deadman switch. A terminal only repeats the last key you hold, so W+A held together won't combine reliably.
6. Press ESC. Rejoin your normal Wi-Fi.

Speeds and the hold timeout are at the top of `drive.py` (`SPEED`, `YAW`, `HOLD_TIMEOUT_S`). Set `HOLD_TIMEOUT_S = None` to make keys latch until you press SPACE.

## Obstacle avoidance: how drive commands are routed
- **Avoidance ON:** drive commands go out as a simulated joystick on `rt/wirelesscontroller`. The library's obstacle-avoidance example says the avoidance service filters that path. On this path the numbers are **stick deflection (0.3 = 30% stick), not m/s**, so the real speed depends on the dog's speed level. It's published at 50 Hz, matching the example.
- **Avoidance OFF or unknown:** commands go out as sport `Move` (api 1008, m/s, 10 Hz). Nothing in the library says avoidance filters this path, so treat it as unprotected.
- **Alternative:** `AVOID_DRIVE_PATH = "api"` in `robot.py` switches to the avoidance service's own Move (api 1003, m/s), with a hand-over (api 1004) at start and exit. It's documented in the library's constants, but no library example uses it. Test it with the dog lifted or in open space before relying on it.

## Goal agent (tool use)
```bash
./run.sh agent --viz --minutes 7 --no-hold "Explore and go through gaps and doorways"
```
`--minutes N` stops him by itself; `--no-hold` closes the viewer at the end (frees port 9090 for the next run). It also runs headless (from a script) - Ctrl+C / SIGINT stop it. At start it prints the battery %; `pose()` reports it too. Tools for spaces: `go_through()` (doorway/gap ahead) / `go_through(bearing)`, `openings()`, guarded `move("forward")`; `say(text)` speaks; turns step away first if his back end would swing into something, and retry if he was pinned.

```bash
./run.sh agent "walk to the end of the hallway and come back"
./run.sh agent --avoid "..."       # obstacle avoidance ON (default OFF)
./run.sh agent --viz "..."         # live Rerun viewer in the browser + sensor recording + map
./run.sh agent --map "..."         # sensor recording + map export, no viewer
./run.sh agent --speed 0.5 "..."   # move speed (m/s; stick deflection with --avoid)
```
`claude-haiku-5-5` decides every action through the tools look(turn_first?), move(forward/left/right, any duration), turn(any angle), pose(), trick(hello/dance/stretch/sit/stand) and finish(reason). Nothing clamps move duration or turn angle. look(turn_first=N) turns, then takes the photo, in one step. pose() reports the distance moved since the previous pose(). The system prompt states the avoidance setting: with `--avoid`, a move that goes nowhere means it's blocked; **without it (the default), the prompt tells the model nothing will stop the dog but its own judgement.** Stand by with the remote. There's no backward move. The run stops after 150 model calls (each tool result tells the model how many remain), on finish() or on ESC. Only the last 3 camera frames stay in the conversation; older ones become `[earlier camera frame, heading N]`, so per-call cost stays roughly flat. That edits history, so requests send `drop_block` (beta `thinking-binding-controls-2026-08-01`): the API drops the model's older *thinking* blocks instead of returning a 400. Its visible text and tool calls are kept. Log: `runs/<ts>-agent.jsonl`. After StopMove every run prints the **drift readout** (see Record); with `--map`/`--viz` it also exports `runs/<ts>-agent.map/`.

## Record + drift test (read-only, you drive with the remote)
```bash
./run.sh record                 # until ESC
./run.sh record --viz           # with the live viewer
./run.sh record --seconds 600   # stop by itself after 10 min
```
Sends **no** motion, stand or StopMove (only subscriptions, video on, lidar on). He's yours to drive with the **physical remote** the whole time, and yours to stop.
1. Tape a start mark on the floor and put him on it, facing a second mark (or a wall feature) so you can match the heading at the end.
2. Start `./run.sh record` and wait for `>>> RECORDING`. After 30 s it prints the **on-dog SLAM probe**: every `rt/uslam/*`, `rt/mapping/grid_map`, `rt/lio_sam_ros2/...` and `rt/qt_*` topic with its message count, rate and first-message structure, then `VERDICT  own SLAM pose: YES/NO   grid map: YES/NO`. If either is YES, tell Claude: the plan is to visualize the dog's own map instead.
3. Drive a 5–10 minute loop around the room with the remote. Finish **exactly on the start mark, facing the same way**. Stand still a few seconds, then ESC.
4. Read the end-of-run output:
   - `DRIFT READOUT`: final pose, path length, start → end straight-line distance and heading change. Because he ended on the mark, **the straight-line distance and heading change are the odometry drift.** Under ~10 cm and a few degrees: no SLAM needed (docs/MAPPING_DECISION.md).
   - `CONNECTION`: `held the whole time` plus a path > 0.5 m means the remote drove him without taking the WebRTC slot. A drop prints `!! WebRTC CONNECTION DROPPED` the moment it happens.
   - `MAP`: the exported `runs/<ts>-record.map/` (cloud.ply, grid.png, map.json).
5. `./run.sh viz runs/<ts>-record.jsonl` replays it; look for doubled walls where he came back past the start.

Telemetry silence is reported (`!! TELEMETRY SILENT`) but doesn't stop the recording: nothing here moves him.

## SLAM (offline loop closure on a recording)
```bash
./run.sh slam runs/<ts>-record.sensors      # or the .jsonl; agent --map/--viz runs work too
```
No dog needed. Corrects the dog's odometry wherever he came back to a place he'd already been, and writes `runs/<ts>-<script>.slam/`: `compare.png` (odometry map | corrected map, path in red), corrected `poses.jsonl`, `cloud.ply`, `grid.png`, `slam.json`. The **SLAM READOUT** gives the estimated drift ("correction at the end") and, for the drift test, start → end distance before and after: if you ended on the tape mark, the smaller the better. It needs a recording where he **walked and came back**: no closures = nothing corrected. Takes about 2 min for a 45-min recording. One-time setup (already done on this laptop): `python3 -m venv .venv-slam && .venv-slam/bin/pip install kiss-slam`.

## Visualization (Rerun, browser viewer)
```bash
./run.sh agent --viz "explore the room"            # live
./run.sh viz runs/<ts>-agent.jsonl                 # replay, no dog needed
./run.sh viz runs/<ts>-agent.jsonl --save x.rrd    # write a file instead of serving
./run.sh viz runs/<ts>-record.jsonl --export       # replay + write the map again
```
Open the printed `http://localhost:9090/?url=...` in a **Windows** browser. Panels: the room in 3D (lidar voxels accumulated in the odom frame, the latest scan in pink, the dog's box and nose arrow, its trail), the **2D occupancy grid** (black obstacle 0.15–1.0 m above the floor, `mapping.OBSTACLE_BAND_M`, white floor, grey unknown; north up; the dog as a red arrow and its path), the camera, the current step's reasoning, and a decision log. Scrub the timeline (`time` or `step`) to watch the map build up. With `--viz` the agent also turns the lidar stream on and records `runs/<ts>-agent.sensors/`; after the run the viewer stays up until ESC. Runs recorded before `--viz` replay with pose track and reasoning only (no camera or lidar was saved); their absolute heading is estimated from the direction of forward moves. A viz error is printed once and ignored: it never stops the run.

## Doorway test (does avoidance refuse a gap he can walk through?)
```bash
./run.sh avoidtest --doorway [--seconds 3]
```
Put him on a marked spot about 1 m in front of the doorway, facing it. Three trials from that mark; between trials, put him back and press SPACE: **C** avoidance ON, joystick 0.3; **B** avoidance OFF, the *same* joystick 0.3 (so C vs B differs only in avoidance, same units); **A** avoidance OFF, sport Move 0.3 m/s (what the agent does by default). Each row logs distance, speed and the per-direction minimum of `range_obstacle`. **B and A have no avoidance: if he's misaligned he walks into the frame. Stand at the doorway with the remote.**

## Door test (scan the room, find the door, go through it)
```bash
./run.sh doortest              # scan, report, then asks before walking
./run.sh doortest --scan-only  # scan and report only
```
Put him **within 2–3 m of the door** (the lidar map only reaches ~3 m) with **1 m clear all round** (he turns in place). He stands, turns 360° in 8 steps, then prints: where he is, the lidar obstacles (labelled with what the camera saw on them), the camera objects with lidar distance, and the openings, doors first (`#1 door 0.80 m wide, 2.30 m away at 163 deg left`). **Nothing walks until you press Enter** (go through #1) **or 2–9** (another); ESC stops. Then he walks to 1.3 m in front of it if it's further than 2.2 m, and `pass_gap` takes him through. If #1 says GAP, no door was found: move him closer and rerun. Without `./run.sh camcal` the camera bearings are approximate (labels still work). Logs: `runs/<ts>-doortest.jsonl`, `.sensors/` (replay, `./run.sh slam` works on it), `.map/`.

## Gap pass (tight doorways / gaps): `G` in drive, `pass_gap` in the agent
Put him 0.8–2 m in front of the opening, roughly facing it (`./run.sh`, then drive there). Press **G**. He measures the opening straight ahead, turns square to it, sidesteps onto its centre line, creeps through at 0.15 and re-centres from the lidar about 10 times a second. He stops by himself once his whole body is clear of the jambs. **SPACE or any drive key cancels.** He refuses without moving if the usable width is under 0.37 m (body 0.31 + 3 cm a side), the opening is over 2.5 m away or skewed over 45°, or his nose is already at the opening and off-centre. He stops early (and prints why) if a cell comes within 1 cm of his side, something is 10 cm in front of his nose, he makes no forward progress for 2.5 s, or the lidar goes quiet. Each press writes `runs/<ts>-gappass.json` with a trace (time, distance along, offset, heading error, commands, left/right clearance). In the agent the model calls `pass_gap(bearing)` and the run log gets an `event: "pass_gap"` row with the same trace. **Tuned only on a simulated dog.** Run it with avoidance OFF first: with it on, the dog's own avoidance may hold him at the jambs (reported as "no forward progress"). Stand at the opening with the remote.

## Say (text to speech through the dog's speaker; no motion)
```bash
./run.sh say                  # type a line, Enter speaks it; Ctrl+D / Ctrl+C quits
./run.sh say "hello there"    # once
```
Speech is made offline on the laptop: Piper if a `models/*.onnx` voice and `piper-tts` are installed, else `espeak-ng`. Then it goes to the dog's megaphone channel (`--file` uses the audio-file player instead). **Untested on the dog:** if it sounds fast and squeaky use `--rate 44100`; if nothing plays try `--file`.

## Camera calibration (once; needed before the agent gets `objects()`)
```bash
./run.sh camcal --make-board      # once: writes docs/checkerboard_9x6.png
./run.sh camcal                   # open the printed http://localhost:9090/... URL
```
Read-only: no motion. Print `docs/checkerboard_9x6.png` and tape it to something rigid and flat, or show it full-screen on a monitor or tablet (turn the brightness up and avoid glare). Hold it in front of his camera; green dots in the viewer mean all corners are found. **SPACE** captures a view. Get 15 to 25 views, holding still for each. Cover the **whole frame, especially the left and right edges and the corners** (that's where the distortion is; the coverage map printed after each capture says what's still thin), tilt the board in different directions up to about 45°, and vary the distance so the board fills a quarter to half of the frame. **ESC** calibrates: it prints the RMS error (under 0.5 px good, over 1 px redo), the true HFOV and a column-to-bearing table, and saves `models/camera_calib.json`, which `vision.py` loads. To recalibrate from the saved frames without the dog: `./run.sh camcal --from runs/<ts>-camcal`.

(`./run.sh fov`, which turns the dog and measures the image shift, is only a cross-check now. In a room it reads low, about 71°, because the camera sits ahead of the turning axis and the parallax looks like a narrower lens.)

## Turn accuracy
```bash
./run.sh turntest
```
**He turns in place**, so clear a 1 m circle. He stands, waits 3 s, then does ±10, ±5, ±15, ±30, ±45, ±90 and ±180°, each settled and read from the IMU, and prints asked, turned and error per turn plus the learned turn parameters (minimum yaw command, coast/spring-back, pulse gain). Per-turn traces go to `runs/<ts>-turntest.jsonl`. Learning starts from scratch every run, so the first turn or two take longer.

## Speed calibration (does move(T) cover 0.3 x T?)
```bash
./run.sh speedcal [--speed 0.3] [--trials 1,2,3,1,2,3,1,2,3]
```
**He walks forward**, one trial per SPACE. Tape a start mark and a straight, clear lane of 1.5 m or more. Each trial: front feet on the mark, SPACE, he walks T seconds and stops. Tape front feet to mark, type the cm and press Enter. Put him back on the mark between trials (remote or `./run.sh`). At the end you get the per-trial table, the real speed fitted from the tape (and from odometry, which the tape also checks), and the % error of the agent's speed assumption.

## Camera-only distance (works without lidar)
```bash
./run.sh camdist --height 0.XX     # floor -> centre of the camera lens, metres, dog standing
```
Needs the camera calibration first (`./run.sh camcal`). He stands and doesn't walk. Use a **person standing** or a **chair** as the target (a cardboard box isn't a class YOLO knows). Per trial: place it, tape floor distance from the dog's **body centre** (about 35 cm behind the nose) to where the target touches the floor, SPACE, type the cm and press Enter. Spread the distances out: 0.6, 0.8, 1, 1.5, 2, 2.5, 3, 4 m. At ESC it fits the camera tilt and prints each trial's error with the tilt fitted on the *other* trials (an honest accuracy number), the lidar distance alongside if the lidar is up, and the two lines for `vision.py`. Frames are saved to `runs/<ts>-camdist/`.

## Dog's own ranges vs ours (read-only)
```bash
./run.sh ranges
```
One line a second: the dog's four `range_obstacle` floats (r0..r3, order undocumented), then our lidar `range_at` at 0 / 90 / 180 / 270° (ahead / **left** / behind / **right**) in a 10° and a 90° sector. Put a box about 1 m away straight ahead, then left, behind and right of him. The r that drops each time is that direction, and its value should track one of our columns. If r0..r3 are all 0, the avoidance service is down (avoidance state is printed at the top).

## API failures are fatal
`agent.py` makes one tiny API call **before the dog stands**. Any API error then or later prints a `!! API FAILURE - STOPPING THE DOG` banner, sends StopMove and exits with code 2. Nothing falls back to moving. It gets its client from `llm.py`, which forces **IPv4**: on the iPhone hotspot IPv6 to the API hangs, and each call used to take 30–40 s. The earlier "APIConnectionError on every call" came from an old Brotli library in the venv (fixed by upgrading to brotli ≥ 1.2.0).

## Sensor probe (read-only, no motion)
```bash
./run.sh probe
```
Listens for 10 s, then reports message counts for the lidar point cloud, lidar state, lidar pose, sport state and camera frames. `YES` means the data arrived over this connection.

## What the messages mean

| Message | Meaning | Fix |
|---|---|---|
| `ERROR SIGNALING_UNREACHABLE` | Can't reach 192.168.12.1:9991 | You're not on the GO2 Wi-Fi, or the dog is still booting. Check the Wi-Fi and wait 30 s. |
| `ERROR TIMEOUT` | No connection within 30 s | Same as above. If it keeps happening, power-cycle the dog. |
| `ERROR ROBOT_BUSY` | Something else holds his one connection | Close the app on every phone. A drive.py that died uncleanly can also hold it for a minute or so; wait, or power-cycle him. |
| `ERROR AES_KEY_REQUIRED` | The firmware now wants the per-device key (Go2 firmware ≥ 1.1.15). This didn't happen on your last connect. | Put `UNITREE_AES_128_KEY=...` in `.env`. The cloud fetch (`get_key.py`) was blocked by Unitree's bot check last time, so retry it while you have internet. |
| `ERROR AES_KEY_REJECTED` | The key in `.env` is wrong for this robot | Re-fetch it, or delete the line if he didn't need one before. |
| `Motion mode: (no answer ...)` | Normal on newer firmware | Ignore it. |
| `BalanceStand -> code N` (non-zero) or `no reply` | He didn't take the stand command | Stand him up with the remote, then run again. |
| READY shows but he doesn't move | Commands are arriving but being ignored | Make sure he's standing (not lying or damped) and that the remote isn't in a mode that overrides app control. Try ESC, then `./run.sh` again. |
| `Avoidance ON -> code N ... did not take` / `[AVOID ?]` | The avoidance service rejected the switch or didn't answer. The Air may not support it. | In drive.py you're on the unprotected sport-Move path; drive carefully. |
| `AVOID ON requested - NO REPLY ...; continuing` | `--avoid` was asked for but the avoidance service didn't answer. The script carries on, on the unprotected sport-Move path. | ESC if you wanted avoidance; power-cycle, then `./run.sh ready`. |
| Avoidance ON but he won't move with W | The avoidance service may need joystick input to be allowed from the API | Press B to turn avoidance off and drive on sport Move, or try `AVOID_DRIVE_PATH = "api"`. Tell Claude the codes you saw. |
| `TrotRun ... -> code N` (non-zero) | This firmware doesn't support TrotRun. It's only in the newer MCF command table. | Use + and L for speed instead. |
| `SpeedLevel ... -> code N` (non-zero), or `lvl ?` | Level change rejected, or the robot didn't report its starting level | `lvl ?` only means the start level is unknown. The first L press sets 0 (normal). |
| `429 Too Many Requests` / `NoSdpAnswerError` | You reconnected too soon after the last session | Wait about 20 s and run it again. |
| `DataChannelTimeoutError` (stuck at ICE `checking`) | Another client holds the dog's connection, or Windows is blocking incoming UDP | Force-quit the Unitree app, and set the Wi-Fi network to **Private** in Windows. |
| `ABORT robot did not answer: rt/api/obstacles_avoid/request api 1001` | The dog's obstacle-avoidance service has stopped (sport commands still work) | Power-cycle the dog, then `./run.sh check` until it says ALL PASS. |
| `!! TELEMETRY LOST - STOPPING THE DOG` | IMU/odometry stopped updating for more than 3 s mid-run | Reconnect. If it repeats, power-cycle. `./run.sh check` shows the telemetry rates. |
| `StopMove failed` on exit | The connection dropped before the stop got through | **Use the remote to stop him.** |

## If he won't stop
Use the physical remote. Killing the laptop side stops new Move commands, but don't count on that alone.

## If the terminal gets stuck
`drive.py` restores the terminal on ESC, Ctrl+C and errors, and `run.sh` runs `stty sane` on exit as a backup. If the terminal is still broken (no echo, Enter does nothing, garbled output):
1. Press Ctrl+J, then type `reset` and press Ctrl+J again. You won't see what you type. Ctrl+J works as Enter when Enter is broken.
2. If that doesn't work, type `stty sane` the same way.
3. If drive.py is still running and keys do nothing, open another terminal and run `pkill -f drive.py`. It shuts down cleanly on that signal and sends StopMove.
4. As a last resort, close the terminal window. **Stop the dog with the remote first.**
