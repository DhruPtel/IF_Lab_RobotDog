# robodog — an LLM-piloted Unitree Go2 Air

## What this is

An IF Lab research project. A Claude model pilots a **Unitree Go2 Air** around a room using the dog's own camera and lidar. Every decision it makes is logged together with its stated reasoning.

The longer-term goal is a **signed, publicly verifiable record of autonomous decisions**. That part is not built yet. Today the decision logs are plain, unsigned JSONL files (see [Logs](#logs)).

<!-- docs/architecture.png was requested here but no docs/ folder exists yet; the diagram below stands in for it. -->

```mermaid
flowchart LR
    subgraph Laptop["Laptop (Ubuntu / WSL2)"]
        A["agent.py<br/>tool-use loop"] -->|messages + last 3 frames| C["Claude API<br/>claude-haiku-5-5"]
        C -->|tool calls: look / move / turn / pose / trick / finish| A
        A --> N["nav.py<br/>IMU turns, odometry, JPEG frames"]
        N --> R["robot.py<br/>connection, commands,<br/>obstacle avoidance, frame pump"]
        A --> L[("runs/*.jsonl<br/>decision log")]
    end
    R <-->|"WebRTC data channel + video track<br/>(unitree_webrtc_connect)"| D["Go2 Air<br/>camera · L1 lidar · IMU<br/>built-in obstacle avoidance"]
```

The dog is the body. All code runs on the laptop. The laptop talks to the dog over WebRTC using [legion1581/unitree_webrtc_connect](https://github.com/legion1581/unitree_webrtc_connect), and to the Claude API over the internet.

---

## Hardware reality (this section saves people days)

- **This is the Go2 Air tier.** SSH is disabled, there's no docking board, and there's no usable onboard compute for our code. **Unitree SDK2, ROS 2 integration and low-level joint control are EDU-only features.** Don't go down those paths on an Air.
- **Everything runs on a laptop** talking to the dog over WebRTC via [unitree_webrtc_connect](https://github.com/legion1581/unitree_webrtc_connect). It's the same channel the Unitree phone app uses. Treat the dog as a body, not a computer.
- **The dog accepts exactly one WebRTC client at a time.** The Unitree mobile app must be **force-quit**, not just backgrounded, or connections stall (ICE stuck at `checking`, or `RobotBusyError`).
- **Reconnecting within about 20 seconds** of the previous session gets **HTTP 429** from the dog's signaling server (often surfacing as `NoSdpAnswerError`). Wait and retry.

---

## Network modes

Getting the network right was the hardest part of this project.

### AP mode — the laptop joins the dog's hotspot

- The dog broadcasts a `GO2-xxxx` Wi-Fi network. The laptop joins it, and the dog is always at `192.168.12.1`.
- It works anywhere, with no other network needed.
- **The laptop loses internet while joined, so there are no Claude API calls.** Fine for `drive.py`, `four_moves.py` and the probe/check/ready scripts. Useless for `agent.py`.
- The hotspot password rotates and is set in the Unitree app.
- Run with `./run.sh <cmd> --mode ap`, or set `UNITREE_MODE=ap` in `.env`.

### STA mode — the dog and the laptop both join a third network

- You need a network that **allows device-to-device traffic.** Campus and enterprise Wi-Fi usually has **client isolation** and blocks it. On campus Wi-Fi we never reached the dog.
- **A phone hotspot works and keeps internet**, so `agent.py` can run. This is our working setup. Two catches:
  - The dog's DHCP address **changes between sessions.** Re-find it each time (see [Setup](#setup-from-scratch), step 7).
  - **Multicast discovery** (finding the dog by serial number) **didn't work on the phone hotspot**, so connect by IP.
- Set `UNITREE_MODE=sta` and `UNITREE_IP=<dog's address>` in `.env`, or pass `--mode sta --ip <addr>`.

### WSL2 users

- **Mirrored networking is required.** Add this to `%UserProfile%\.wslconfig` on Windows, then run `wsl --shutdown`:
  ```ini
  [wsl2]
  networkingMode=mirrored
  ```
- **The Wi-Fi network's profile must be *Private* in Windows** (Settings → Network & internet → Wi-Fi → the network → Network profile type). On *Public*, the Windows firewall blocks the inbound UDP that WebRTC's ICE needs. Signaling then succeeds but the connection hangs at `ICE checking` and fails with `DataChannelTimeoutError`. We hit exactly this, and switching to Private fixed it.

---

## Known traps

Each of these cost hours. Most are already handled in code; they're listed so nobody undoes the fix.

| Trap | Symptom | Fix (where) |
|---|---|---|
| **Brotli < 1.2.0 in the venv** | *Every* Anthropic API call fails with `APIConnectionError`. The real cause, hidden in `__cause__`, is `TypeError: process() takes no keyword arguments`: the HTTP client (`httpx2`) can't decompress the API's brotli responses. | `pip install -U "brotli>=1.2.0"` |
| **IPv6 to `api.anthropic.com` hangs on an iPhone hotspot** | API calls work but take 30–40 s each | `llm.py` forces IPv4 (`local_address="0.0.0.0"`). Calls take about 1 s. |
| **Only the first video callback ever gets frames** | `look()` returns "no frame" although the video channel is "on" | The driver hands the video track to registered callbacks one after another, and each loops forever. `robot.py` registers **one** frame pump right after connecting, and everything reads `robot.frame`. Don't call `add_track_callback` anywhere else. |
| **The dog's video service stops sending** | The track is offered and the channel switched on, but **zero** video packets arrive, even in `sensors_probe.py` | Power-cycle the dog. `agent.py` refuses to run blind (`REQUIRE_CAMERA = True`). |
| **The obstacle-avoidance service stops answering** | Requests to `rt/api/obstacles_avoid/request` get no reply (scripts print `AVOID ... NO REPLY` and carry on with avoidance treated as off). Sport commands, telemetry and camera still work. `rt/multiplestate` loses its `obstaclesAvoidSwitch` / `speedLevel` / `bodyHeight` fields, and `range_obstacle` reads all zeros. | Power-cycle the dog. `./run.sh check` tests for this. |
| **Telemetry freezes mid-run** | IMU and odometry stop updating; turns report exactly the requested angle (timed fallback), and every `pose()` says 0.00 m. The agent read this as "blocked in every direction" and quit. | `nav.py` now treats IMU/odometry silent for more than 3 s as fatal: a `TELEMETRY LOST - STOPPING THE DOG` banner, StopMove, exit code 3. Scripts also refuse to start without telemetry. |
| **H264 decode warnings at startup** | Decoder errors and warnings scroll by on connect | Normal: the decoder is waiting for a keyframe. |
| **Joystick yaw sign** | Every turn on the avoidance path went the **opposite** way: +90 asked, −86 measured, consistently over 23 turns | On this dog, `rt/wirelesscontroller` `rx+` turns **right**. The driver example labels it "turn left". Confirmed from IMU heading vs. odometry travel direction. Fixed in `robot.py` (`rx = -z`), and `nav.turn_by` now aborts a turn that goes 20° the wrong way. Confirmed on the dog on 2026-11-15: +90 asked gave +86 measured. |
| **With obstacle avoidance ON, speeds aren't m/s** | "0.3" is slow, and turns don't match rad/s | On the avoidance path, motion is sent as simulated joystick input (`rt/wirelesscontroller`), so values are **stick deflection (−1..1)**, scaled by the dog's speed level. Turns are closed-loop on IMU yaw instead of timed. |
| **Obstacle avoidance holds the dog** | A move that "succeeds" but covers about 0 m | Avoidance stopped him short of a chair: distance from home 0.80 → 0.81 → 0.82 → 0.83 m over four bursts. `agent.py`'s `pose()` reports distance moved since the last call, so the model can tell it's blocked. Whether avoidance also clamps motion in open space is untested; `avoid_test.py` measures it. |
| **`Error in callback Robot._frame_pump` at exit, next connect fails for 30–60 s** | Logged by the driver as the peer closed while the frame pump was still inside `track.recv()` | `robot.py` now runs the pump as its own task; `Robot.close()` switches video off, cancels the pump and **awaits it before `pc.close()`**. Every script exits through `close()` (fake-tested; confirm on the dog that the next connect works after ~20 s). |
| **One callback per topic** | A second `subscribe()` to a topic silently replaces the first callback: subscribe to `rt/lf/sportmodestate` from a recorder and `nav.py` stops getting IMU (turns and the telemetry-loss stop break) | The driver's `pub_sub.subscriptions` is a plain dict. Anything else that needs sportmodestate hooks `Nav.state_tap` instead of subscribing (`feed.py` does this for IMU recording). |
| **Rerun on WSL** | The native viewer has no window | `viz.py` serves the **web** viewer: open the printed `http://localhost:9090/?url=...` in a Windows browser (mirrored networking forwards localhost). |
| **API failures are fatal by design** | — | `agent.py` makes a tiny preflight call **before the dog stands**. Any API error prints a `!! API FAILURE - STOPPING THE DOG` banner, sends StopMove and exits with code 2. Nothing falls back to moving blind. |
| **Haiku 5.5 history-editing check** | Possible 400s once old images are pruned from the conversation | `agent.py` sends `thinking.block_binding.prefix_mismatch_behavior: "drop_block"` (beta `thinking-binding-controls-2026-08-01`), so the API drops invalidated older thinking blocks instead of failing. |
| **Unitree cloud login is bot-protected** | `get_key.py` gets an HTML challenge page (`EO_Bot_Ssid`) instead of JSON | Not worked around. Our dog connected without an AES key; see Setup, step 6. |

---

## Sensors available

Measured on our Go2 Air over WebRTC with `./run.sh probe` (10 s listen, read-only). **No bolt-on sensors are needed.** The camera, lidar point cloud and odometry all reach the laptop.

| Data | Topic | Rate seen | Notes |
|---|---|---|---|
| Lidar point cloud | `rt/utlidar/voxel_map_compressed` | 7.3 / s | Enable by publishing `"on"` to `rt/utlidar/switch`. Compressed voxel map, decoded by the driver (`libvoxel` or `native`). The lidar is front-mounted: **the dog can't see what's behind it.** |
| Lidar state | `rt/utlidar/lidar_state` | 5.0 / s | |
| Lidar odometry pose | `rt/utlidar/robot_pose` | 18.7 / s | `data.pose.position.{x,y,z}` + quaternion, `frame_id: "odom"`. `nav.py` uses this as position. |
| Sport state | `rt/lf/sportmodestate` | 20 / s | `position`, `velocity`, `imu_state.rpy` (yaw used for headings), `range_obstacle`, foot data |
| Multiple state | `rt/multiplestate` | 1.0 / s | Includes `obstaclesAvoidSwitch`, `speedLevel`, `volume`, … |
| Camera | WebRTC **video track** (not a data topic), via `conn.video.switchVideoChannel(True)` | ~11–12.5 fps | 1280×720. Downscaled to 640 px wide JPEGs before going to Claude. |

---

## Sport commands

All on topic **`rt/api/sport/request`** (`RTC_TOPIC["SPORT_MOD"]`). The firmware reports motion mode **`mcf`**.

| Command | api_id | Parameter | Notes |
|---|---|---|---|
| `Move` | **1008** | `{"x": vx, "y": vy, "z": vyaw}` | x forward, y left, z yaw. Sent **fire-and-forget** and re-sent at 10 Hz while moving. |
| `BalanceStand` | **1002** | — | Sent at the start of every script |
| `StopMove` | **1003** | — | Sent on every exit; also leaves Pose |
| `Pose` | **1028** | `{"data": true}` | Leave it with `StopMove` |
| `Dance1` | **1022** | — | |
| `MoonWalk` | **1305** | — | In the driver's older `SPORT_CMD` table only. **Rejected on `mcf` firmware.** |

**MCF no-reply variant (firmware 1.1.7+):** the driver's `sportmode_mcf.py` example sends `Move` without waiting for a reply. The request header carries `"policy": {"priority": 0, "noreply": true}`, and it goes out with `publish_without_callback`. `robot.py` sends every Move this way, since a 10 Hz loop can't wait for responses. Other commands are request/response, and their reply code is printed (0 = accepted).

Obstacle avoidance has its own topic, `rt/api/obstacles_avoid/request`: `SWITCH_SET` 1001 `{"enable": bool}`, `SWITCH_GET` 1002, its own `MOVE` 1003 `{"x","y","yaw","mode":0}`, and `USE_REMOTE_COMMAND_FROM_API` 1004. With avoidance on, `robot.py` drives through `rt/wirelesscontroller`, the path the driver's avoidance example demonstrates. The 1003 path is available via `AVOID_DRIVE_PATH = "api"` but has not been run on the dog.

---

## Setup from scratch

Assumes a fresh Ubuntu 24.04 machine (native or WSL2 with mirrored networking).

1. **System packages:**
   ```bash
   sudo apt update
   sudo apt install -y git python3-venv python3-pip portaudio19-dev
   ```
2. **This repo and a virtualenv:**
   ```bash
   git clone <this-repo-url> robodog && cd robodog
   python3 -m venv .venv
   source .venv/bin/activate
   ```
3. **The WebRTC driver.** Clone it inside the repo (it's gitignored) for its examples, then install it:
   ```bash
   git clone https://github.com/legion1581/unitree_webrtc_connect.git
   pip install ./unitree_webrtc_connect
   ```
4. **Python dependencies for `agent.py`.** The Brotli pin matters; see [Known traps](#known-traps). `rerun-sdk` is only for `--viz` / `./run.sh viz` (0.43.2 tested):
   ```bash
   pip install anthropic "brotli>=1.2.0" pillow rerun-sdk
   ```
   **Object detection** (`vision.py`, the agent's `objects()` tool and the viewer overlay). Install torch from the CPU index first, or ultralytics pulls ~2 GB of CUDA. Then fetch the weights once, while you have internet; after that detection runs offline (AP mode). Tested: torch 2.15.0+cpu, ultralytics 8.4.226.
   ```bash
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   pip install ultralytics
   mkdir -p models && (cd models && python -c "from ultralytics import YOLO; YOLO('yolov8n.pt')")
   # models/yolov8n.pt, 6.5 MB, sha256 f59b3d83...c83b36 (gitignored)
   ```
5. **Create `.env`** in the repo root (it's gitignored). Names only; fill in your own values:
   ```bash
   UNITREE_MODE=sta            # sta (shared network) or ap (dog's hotspot)
   UNITREE_IP=                 # dog's address on the shared network; sta mode only
   ANTHROPIC_API_KEY=          # for agent.py
   UNITREE_AES_128_KEY=        # only if the dog demands it (see step 6)

   # only for get_key.py (step 6); the script deletes UNITREE_PASSWORD after use
   UNITREE_EMAIL=
   UNITREE_PASSWORD=
   ```
   `chmod 600 .env`.
6. **Serial number and AES key.**
   - **The key:** our dog (motion mode `mcf`) connected in both AP and STA modes **with no AES key set**. The driver says firmware ≥ 1.1.15 requires a per-device key. If yours does, every connect fails with `AES_KEY_REQUIRED`. `python get_key.py` logs into Unitree's cloud with `UNITREE_EMAIL` and `UNITREE_PASSWORD` and writes `UNITREE_SERIAL` and `UNITREE_AES_128_KEY` to `.env`. **When we tried it, the cloud answered with a bot-check page instead of JSON, so this path is unproven.**
   - **The serial number** is printed on the dog and shown in the Unitree app. It's only needed for multicast discovery.
7. **Find the dog's IP (STA mode).** Fully close the Unitree app first.
   - Try multicast discovery first. It returns `{serial: ip}` and usually finds nothing on phone hotspots:
     ```bash
     python -c "from unitree_webrtc_connect import discover_ip_sn; print(discover_ip_sn(timeout=10))"
     ```
   - Otherwise, check the hotspot's or router's client list, or the Unitree app.
   - Or scan the subnet for the dog's signaling port, TCP **9991**:
     ```bash
     nmap -p 9991 --open <your-subnet>/24
     ```
   Put the address in `UNITREE_IP`. It changes between sessions on a phone hotspot.
8. **Verify before anything moves.** After a power cycle, start with `./run.sh ready` and wait for `READY`. Then both checks below are read-only:
   ```bash
   ./run.sh check    # request replies (sport, motion mode, obstacle avoidance) + telemetry + camera
   ./run.sh probe    # every sensor topic and its rate
   ```
   You want `ALL PASS` from `check` and `YES` on every probe row. An obstacle-avoidance FAIL or a camera `no` both mean: power-cycle the dog and check again.
9. **First motion.** Clear the floor, hold the remote, then try `./run.sh four` (about 10 s of small random moves) or `./run.sh` (keyboard driving).

`RUNBOOK.md` has the operator procedure and a table of every error message.

---

## Where to look

"On the dog" means it has actually been run on the real Go2. "Fake-tested" means it has only been run against a simulated dog (and, for `agent.py`, sometimes the real Claude API).

| File | What it does | When you'd run it | Status |
|---|---|---|---|
| `robot.py` | Shared core: connection (`--mode`/`--ip`/`.env`), sport commands, obstacle-avoidance switch, velocity routing (sport Move vs. joystick), the single video frame pump, raw-terminal and ESC handling | Imported by everything | **Current.** Used in every on-dog run. |
| `nav.py` | IMU heading (degrees clockwise from start), closed-loop turns, timed driving, odometry pose (+ full 3D pose for viz), latest frame → 640 px JPEG | Imported by agent, avoid_test | **Current.** |
| `llm.py` | One Claude client: key from `.env`, IPv4 only, no retries, preflight check, fatal-error banner | Imported by agent.py | **Current** |
| `agent.py` | **The main thing.** Goal on the command line; `claude-haiku-5-5` drives through the tools `look(turn_first?)`, `move`, `turn`, `pose`, `range_at`, `ranges`, `nearest_obstacle`, `gap_width`, `objects` (once the FOV is measured), `trick`, `finish`. The lidar starts with `--map`/`--viz`, or on the first tool call that needs a distance. With `--viz`, detections are drawn on the camera ("chair 1.4 m"). Up to 150 steps, only the last 3 frames kept in history. | `./run.sh agent "your goal"` | **Current.** On the dog: a 43-step run on 2026-11-13 with inverted turns, and a 28-step run on 2026-11-15 with turns in the right direction, which ended when telemetry froze (now fatal). |
| `viz.py` | Rerun **browser** viewer: camera, lidar voxels accumulated in the odom frame, a **2D occupancy grid** beside the 3D view, dog pose/heading, the agent's reasoning and actions on one timeline. Live via `agent.py --viz` / `record.py --viz`, or replay any `runs/*-agent.jsonl` / `*-record.jsonl` (`--export` writes the map) | `./run.sh agent --viz "goal"`; `./run.sh viz runs/<ts>-agent.jsonl` | **New.** Fake-tested; replay tested on the real 11-13 and 11-15 logs. Not yet on the dog. |
| `record.py` | **Read-only** recorder for the drift test: you drive with the physical remote, it records camera/lidar/pose/IMU, **probes the dog's own SLAM/grid-map topics** (`rt/uslam/*`, `rt/mapping/grid_map`, `rt/lio_sam_ros2/...`, `rt/qt_*`), and at the end prints the drift readout, a connection report (did the WebRTC session survive the remote?) and exports the map. Sends no motion, stand or StopMove | `./run.sh record [--viz] [--seconds N]` | **New.** Fake-tested only. |
| `slam.py` + `slam_backend.py` | **Offline loop-closure SLAM** on a `.sensors/` recording. Local maps every 1 m of travel; the dog's odometry links them; loop-closure candidates from odometry proximity and KISS-SLAM's MapClosures, each verified by ICP, voxel overlap and a drift-plausibility gate; KISS-SLAM's pose-graph optimiser. Backend runs in its own `.venv-slam` (dependency pins). Writes `<ts>.slam/` (corrected poses, map, compare.png, slam.json) | `./run.sh slam runs/<ts>-record.sensors` | **New.** Synthetic room, 2 laps, 25.6 m, injected drift 0.41 m / 10.2 deg: estimated 0.38 m / 9.7 deg; mean error vs truth 0.17 -> 0.05 m. No-drift run: corrects 1 cm. Real 11-15 recording (stationary): 83 closures, all within 2 cm of odometry. Not yet on a recording where he walked |
| `mapping.py` | No-SLAM map building: voxel accumulation, 2D occupancy grid, drift tracker (path vs straight-line displacement), map export (PLY + PNG + JSON) | Imported by viz, feed, agent, record | **New.** Fake-tested. |
| `ranging.py` | Lidar distances for the agent: `range_at`, `ranges` (synthetic 360° scan), `nearest_obstacle`, `clearance`, `gap_width`, measured on the latest lidar window (≈3 m range) and the current pose. Body size, obstacle band and gap probe distance are constants at the top. `python ranging.py` checks every function against a synthetic room | Imported by agent | **New.** Synthetic-room and fake-dog tested; not yet on the dog. |
| `doortest.py` | Scripted (no LLM) test: 360° scan, lidar obstacle blobs + YOLO labels + positions, door finding on the accumulated lidar map (gap sweep; door = both jambs on wall blobs with wall continuing), operator confirms, approach + `pass_gap` | `./run.sh doortest [--scan-only]` | **New.** Synthetic room: door found from 3 poses (centre ±3 cm, width 0.80 of 0.85 m); full sim run from 3.0 m and 2.3 m (behind him): through, 23–24 cm clearance, no contact. One false 'door' listed in one pose (operator picks). Not on the dog |
| `walk.py` | Guarded straight walk: stops ~0.3 m before anything in his lane (body 0.36 m incl. legs; door frames beside him don't count), bump stop, IMU heading hold; camera stairs/drop-off check before walks > 1 m; the agent's `move("forward")` uses it | `./run.sh walk [--dist M] [--viz] [--camera]` | **New.** Sim tests pass; on the dog 12-04 |
| `camcheck.py` | Camera confirmation (Claude, Haiku): when the lidar wants to stop, the lower part of the frame is checked - CLEAR lets him continue one 0.3 m leg (bump stop stays on), BLOCKED stops; `drop_ahead()` checks for stairs/drop-offs (the lidar cannot see them on polished floors). Frames saved to `runs/<ts>-agent.camchecks/` | Imported by agent, walk, gap_pass | **New.** Checked on recorded frames; on the dog 12-04 |
| `tests/` | Simulated Go2 (`sim.py`: yaw dead band, ignored small lateral commands, drift, sway, lag, 7 Hz voxel lidar, collision check) + `run_all.py`: every 12-04 scenario | `.venv/bin/python tests/run_all.py [gap walk through turn]` | 13/13 |
| `gap_pass.py` | `pass_gap`: through a tight opening in one closed-loop manoeuvre. Jambs from `ranging.gap()`, square up (IMU turn), sidestep onto the centre line, creep through re-centring from each lidar window, stop when clear or when too close to anything. Constants at the top. Run-time stops: side contact, front obstacle, no progress, lidar stale | Agent `pass_gap(bearing)`; `G` in `drive.py` | **New.** Fake-dog tested (doors 0.42–0.80 m, 30 cm / 20° off: all through, no contact; 0.36 m refused; obstacle behind the door stops him). Not on the dog. |
| `vision.py` | `objects()`: YOLOv8n detections on the latest frame; box centre → bearing via the measured camera FOV, lidar sector → distance. Things only (COCO has no door or wall; gaps are `gap_width()`). Offline, no `llm.py`. Bearings go through the calibrated lens model (`vision.Camera`, from `./run.sh camcal`), which is **missing until camcal has been run**; until then the agent isn't offered `objects()`. `python vision.py` checks the geometry | Imported by agent, feed (overlay), viz (`--detect`) | **New.** Synthetic-room, recorded-frame and fake-dog tested; not on the dog. |
| `camcal.py` | Checkerboard camera calibration: focal length **and** lens distortion (standard and fisheye models, keeps the better one), RMS error, true HFOV, column → bearing table → `models/camera_calib.json`. Read-only. `--make-board`, `--from <folder>` | `./run.sh camcal`, once | **New.** Synthetic test: a rendered fisheye lens with a true HFOV of 126.4° was recovered as 126.1°, with bearings within 0.26° across the frame. |
| `fov.py` | Superseded cross-check: FOV from IMU-measured turns + ORB feature matches. Biased low in a room by parallax (read 71° on the dog). **Moves the dog** | `./run.sh fov` | Superseded by camcal. |
| `turntest.py` | Turn accuracy: a sequence of turns through `nav.turn_by` (closed loop via `nav.turn_to`: learns the minimum yaw command, coast/spring-back and pulse gain; small errors corrected with timed pulses), asked vs settled IMU heading, per-turn traces in the log. **Turns in place** | `./run.sh turntest [--turns ...]` | **New.** Fake-tested with a dead band, lag and spring-back: worst 1.6°. On the dog with the first version: undershot, mean 4.4°. |
| `speedcal.py` | Speed calibration: forward trials of T s, odometry + typed tape distance, fit of the real speed vs. the commanded 0.3. **Moves the dog** | `./run.sh speedcal` | **New.** Fake-tested. |
| `camdist.py` | Camera-only distance experiment: YOLO target's floor-contact row → distance (`vision.ground_distance`), camera tilt fitted from taped trials, leave-one-out error; lidar alongside if up. Stands, no walking | `./run.sh camdist --height 0.XX` | **New.** Geometry round-trip and fake-tested. |
| `ranges.py` | **Read-only.** The dog's `range_obstacle` (r0..r3) next to our `range_at` at 0/90/180/270° (10° and 90° sectors), once a second. To settle the field order and compare | `./run.sh ranges` | **New.** Fake-tested. |
| `feed.py` | Live sensor plumbing without Rerun: `Recorder` (the `.sensors/` sidecar) and `LiveFeed` (pose/camera/lidar into drift tracker, map, recorder, viewer) | Imported by agent, record | **New.** Fake-tested. |
| `drive.py` | Keyboard teleop: W/S/A/D/Q/E, SPACE stop, B avoidance toggle, +/− speed, R TrotRun, L speed level, U/I/O tricks, **1-4 turn to heading 0/90/180/270, [ ] exact 90° turns (`nav.turn_to`), M lidar sweep, N nearest obstacle** | `./run.sh` | **Current.** On the dog (driving). |
| `ready.py` | Blocks after a power cycle until every subsystem passes in one attempt (signaling, data channel, sport, motion mode, avoidance service, telemetry, camera, lidar). One in-place status line, retries every 15 s, backs off on 429, 10-minute limit. After a pass it waits 25 s so the next connect isn't refused (429), then prints READY. Read-only (switches the lidar stream on). | `./run.sh ready`, after every power cycle | **Current.** Fake-tested. On the dog only while it was unreachable. |
| `health_check.py` | Read-only health check: request/response from sport, motion switcher and obstacle avoidance, telemetry rates, camera; one PASS/FAIL line each | `./run.sh check`, at the start of every session | **Current.** On the dog. |
| `sensors_probe.py` | Read-only check of lidar, odometry, state topics and camera | `./run.sh probe`, before any session | **Current.** On the dog. |
| `avoid_test.py` | Four 1.5 s forward trials (avoidance off/on × sport Move/joystick/avoid-API), measured with odometry. `--doorway`: three trials from one start mark in front of a doorway (ON joystick / OFF joystick / OFF sport Move), operator re-places him between trials, logs `range_obstacle` minima | `./run.sh avoidtest [--doorway]` | **Current.** Fake-tested only. |
| `four_moves.py` | Smoke test: 4 random moves, 1.5 s each | `./run.sh four`, first motion of a session | **Current.** Fake-tested only. |
| `get_key.py` | Fetches serial and AES key from Unitree's cloud | Only if the dog demands a key | Blocked by the cloud's bot check when tried |
| `envfile.py` | Tiny `.env` reader/writer | Imported | Current |
| `run.sh` | Activates the venv and runs a script: `drive` (default), `agent`, `record`, `ready`, `check`, `probe`, `viz`, `four`, `avoidtest`, `ranges`, `camcal`, `fov`, `speedcal`, `camdist`. Extra args pass through. Restores the terminal on exit. | Always | Current |
| `RUNBOOK.md` | Operator procedure, every key, every error message and its fix, how to recover a stuck terminal | Before and during a session | Current |
| `NOTES.md` | Field notes | — | — |

---

## Logs

Every run writes one JSON object per line to `runs/<YYYYMMDD-HHMMSS>-<script>.jsonl`. **`runs/` and `.env` are gitignored.** Camera images are **not** stored in the decision log, only flagged. With `--viz` or `--map` (and always for `record`), camera/lidar/pose/IMU go to a `runs/<ts>-<script>.sensors/` folder for replay, and the map is exported to `runs/<ts>-<script>.map/` at the end. Every agent and record run ends with a printed **drift readout**.

### `*-agent.jsonl` (agent.py)

| Row | Fields |
|---|---|
| start | `t`, `event: "start"`, `goal`, `model`, `start_pos` ([x, y] metres, odometry frame), `avoid`, `path`, `speed`, `viz`, `map` |
| one per model call | `t`; `step` (1…150); `stop_reason` (`tool_use`, `end_turn`, …); `text` (the model's visible reasoning for this step); `usage.in` / `usage.out` (tokens); `images_in_history` (≤ 3); `pruned_now` (frames turned into placeholders before this call); `thinking_dropped` (older thinking blocks the API dropped after pruning); `calls` (list of `{tool, input, result, image}`); `pose` / `pose_after` ([x, y] before and after the tools ran); `heading_deg` (clockwise from the start heading); `yaw_rad` (absolute IMU yaw, CCW) and `t_response` (when the model answered) in newer logs |
| objects | `t`, `event: "objects"`, `objects` (label, `bearing_deg` + = left, `distance_m`, `confidence`, `box`, `camera_bearing_deg`), `pose`, `heading_deg`. One per `objects()` call |
| ranges | `t`, `event: "ranges"`, `step_deg`, `ours_right_positive` ({bearing: metres or null}, positive = right), `dog` (the dog's own `range_obstacle` [4 floats, order undocumented] and its age in s, or null), `pose`. One per `ranges()` call, for comparing our lidar numbers with the dog's |
| end | `t`, `event: "end"`, `why` (`finish: <reason>`, `step limit (150)`, `ESC / Ctrl+C`, or `API FAILURE: …`) |
| summary | `t`, `event: "summary"`, `drift` (see below), `map` (export line or null), written after StopMove |

### Other scripts

| Log | Fields |
|---|---|
| `*-avoidtest.jsonl` | `t`, `trial`, `desc`, `seconds`, `value`, `mode` (`open`/`doorway`), `range_obstacle_min_m` (per-direction minimum during the trial), `dist_m`, `speed_mps`, `yaw_change_deg`, `avoid_on`, `p0`, `p1` |
| `*-record.jsonl` | `start` (`script`, `sensors`, `probe_topics`), `disconnect` (`at_s`) if the WebRTC session dropped, `end` (`why`, `drift`, `disconnects`, `stalls` [[start_s, length_s]], `recorded` counts, `map`, `held_s`, `probe` msg counts per topic) |
| `*.sensors/` (`--viz`/`--map`, record) | `poses.jsonl` (`t` unix s, `p` xyz, `q` xyzw, `src` robot_pose/sportmodestate, ~10 Hz), `imu.jsonl` (`t`, `rpy`, `gyro`, `acc`, `q`, `range_obstacle`; every sportmodestate message, ~20 Hz), `cam/<unix ms>.jpg` (640 px, ~2 Hz), `lidar/<unix ms>.npz` (`k` int16 voxel indices, `res` metres, ~1 Hz; points = k × res, odom frame). Record only: `probe.json` (per topic `count`, `rate_hz`, `first_s`, `last_s`, `structure`) and `probe/<topic>.json` (+ `.bin` if binary): the first message |
| `*.map/` | `cloud.ply` (binary PLY, float xyz + rgb by height, odom frame), `grid.png` (occupancy, ROS map_server values: 0 occupied, 254 free, 205 unknown; row 0 = max y), `map.json` (`cloud.voxel_resolution_m`, `grid.resolution`, `grid.origin` = odom x, y of the lower-left corner of the lower-left pixel, `floor_z`, `obstacle_band_m`, cell counts, `drift`) |
| drift (in logs and `map.json`) | `start`/`end` {`x`, `y`, `yaw_deg`}, `path_m` (counted in ≥ 5 cm steps, so gait sway doesn't inflate it), `displacement_m` (straight line start → end), `displacement_pct_of_path`, `heading_change_deg`, `dx_m`, `dy_m`, `duration_s`, `samples`, `max_gap_s` |

---

## Safety

- **An operator supervises every run**, standing near the dog with the **physical Unitree remote in hand. The remote is the real emergency stop.** ESC or Ctrl+C on the laptop sends StopMove and is the normal way to stop a script, but it depends on the laptop, the network and the WebRTC link all working.
- **Clear the floor** before any motion, especially for autonomous scripts. People nearby should know the dog may move without warning.
- **Rear blind spot:** the camera and lidar face forward, so the dog can't detect what is behind it. Backward motion isn't offered to the LLM, and the autonomous scripts only walk forward and turn in place. Backward is available only in `drive.py` (the S key), where you're watching.
- **Speeds:** default 0.3 (m/s on the sport path; stick deflection with `--avoid`). `agent.py --speed` changes it. There are **no** duration, turn-angle or speed clamps any more (removed 2026-11-15, proof-of-concept choice): the agent asks for whatever it wants. Running gaits (`drive.py` R and L) are for open space only.
- **Obstacle avoidance is OFF by default.** Every script takes `--avoid` to switch it on and never refuses to start over it (if the service doesn't answer, it says so and carries on). With avoidance off, **nothing stops the dog but the model and you**; the agent's system prompt says so.
- **What still stops him:** ESC / Ctrl+C (StopMove, terminal restored), any API failure (StopMove, exit 2, no blind fallback), IMU/odometry silent > 3 s (StopMove, exit 3).
- **Failure means stop:** API failures, a missing camera (agent.py), frozen IMU/odometry and unanswered robot requests all stop the dog. Nothing falls back to motion it can't justify.
