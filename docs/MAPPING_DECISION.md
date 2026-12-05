# Mapping decision: visualization, SLAM, and how to fit it into one WebRTC client

*2026-11-15. Research only. Nothing installed or built.*

How evidence is marked: **[data]** means we checked our own logs or code. **[src n]** is a cited source (list at the end). **[guess]** is our reasoning without a source or measurement behind it.

> **Update 2026-12-04:** offline SLAM is now built (`slam.py`, `./run.sh slam`), at the user's request, ahead of the drift test. It follows path (a) below: own venv, offline on recordings, never in the live loop. Two findings from building it: MapClosures at its default 0.5 m (and even 0.1 m) density resolution finds **no features at room scale** (identical maps don't match), so proximity candidates from odometry do most of the work and MapClosures runs at 0.02 m as a second source; and KISS-SLAM's own voxel-map normals need several points per voxel, so normals are estimated with Open3D on our 5 cm voxels.

## TL;DR

- **Visualization: stay on Rerun.** It does everything we need, needs only pip, needs no account, and is already working.
- **SLAM: not yet.** The dog already does the hard part, lidar-inertial odometry. The only thing SLAM adds that we would notice in one room is loop closure, and we haven't shown drift that needs it.
- **Path: (a), in-process, single client.** Use the loop-closure half of the KISS stack (`map_closures`, packaged in `kiss-slam`), not KISS-ICP. KISS-ICP on its own adds nothing: it re-estimates odometry the dog already gives us, from data the dog already registered with that odometry.
- **First step: measure drift.** Record a 10-minute hand-driven loop and compare where the dog thinks it ended with a tape mark on the floor. Then decide whether loop closure is needed at all.

---

## What we actually receive (this shapes every answer)

Checked in `unitree_webrtc_connect` and our logs:

- **The voxel map is a local rolling window, not a global map.** **[data]** The native decoder (`lidar/lidar_decoder_native.py`) unpacks a 128 × 128 × N bit grid (x = 16 bytes × 8 bits, y = 0x800/16 = 128). It returns `index × resolution + origin`, with resolution 0.05 m. That makes a **6.4 m × 6.4 m window** whose origin moves with the dog, in the odom frame. Our viz unions these windows, and that union is the "room map".
- **It's already fused, not a raw scan.** **[data]** Each message is an occupancy volume the dog has already registered with its own odometry. We have **no raw per-sweep point cloud** over WebRTC. The constants list `rt/utlidar/voxel_map` and `voxel_map_compressed`, and no `utlidar/cloud`. This matters for any scan-matching package.
- **The IMU is only ~20 Hz** (`rt/lf/sportmodestate`). **[data]** That's far below the 200+ Hz that tightly coupled lidar-inertial packages expect.
- **The odom origin is set at power-on, not per connection.** **[data]** `start_pos` was (−0.13, 1.23) on 11-13 and (0.38, 0.34) on 11-15, never (0, 0). Runs within one power cycle therefore share a frame, which helps if we ever merge runs.
- **The dog may run SLAM itself.** **[data]** The driver's topic table lists `rt/uslam/frontend/odom`, `rt/uslam/cloud_map`, `rt/uslam/localization/*`, `rt/mapping/grid_map`, `rt/lio_sam_ros2/mapping/odometry`, and pose-graph topics (`rt/qt_add_node`, `rt/qt_add_edge`). **We have never probed these on our Air.** **[guess]** A forum thread describes L1-based Go2s as offering "saved-map localization only, no SLAM" [src 15], so they may be EDU-only or silent. Probing them is free and read-only.

---

## 1. Visualization: Rerun vs. Foxglove vs. others

| | **Rerun** (current) | **Foxglove** | **Lichtblick** (open Studio fork) |
|---|---|---|---|
| Logging side | `pip install rerun-sdk`, no ROS **[data: installed, 0.43.2]** | `pip install foxglove-sdk`, WebSocket server, no ROS [src 2] **[data: PyPI 0.31.0 has abi3 wheels]** | Uses Foxglove's WebSocket/MCAP protocol, so the same `foxglove-sdk` logger |
| Viewer | Web viewer **served by our own process** (`serve_web_viewer`), opened in a Windows browser over mirrored localhost **[data: fake-tested, HTTP 200]** | app.foxglove.dev or a desktop app. **A Foxglove account is required** [src 1, 3]. Free tier: 3 users, 10 GB [src 1]. Development has been closed source since Foxglove 2.0 [src 3] | Hosted in the browser or run with Docker, open source [src 4] |
| Timeline + text | One timeline across images, points, transforms and `TextLog`/`TextDocument`, with scrubbing **[data: in viz.py now]** | Strong: Log and Raw Message panels, plus a 3D panel | Same as Foxglove 1.x |
| ROS 2 | Not native (bridges exist) **[guess]** | First class. `go2_ros2_sdk` already launches `foxglove_bridge` [src 6] | First class |
| Limits | The wasm web viewer has a fixed memory ceiling (~2.5 GB in one version) and drops the oldest data first [src 5]. viz.py is now sized for ~45 MB per 10 minutes **[data: benchmark]** | Account and cloud dependency for the web app | Smaller community; its future depends on BMW and volunteers **[guess]** |

**Verdict: Rerun is the right call.** It is the only option where everything is pip-installed and served from our own process, with no account and no extra service. The agent's reasoning as text on the same timeline as sensors is native to it, and it already works. Foxglove would win only if we went ROS (path b or c), because that ecosystem expects it. It also has a ready 2D occupancy-grid panel. Even then, the Foxglove SDK can sit beside Rerun later, so nothing is lost by staying.

---

## 2. Is SLAM needed?

What a SLAM package adds beyond accumulating `voxel_map_compressed` in the odom frame:

| Capability | Accumulating dog odom + voxels (what we do now) | SLAM adds |
|---|---|---|
| Local consistency | Already good: the dog fuses lidar and IMU itself | Nothing |
| **Drift** | Uncorrected. Over time, walls revisited later appear twice, offset | Only with **loop closure**. Odometry-only SLAM (KISS-ICP) drifts too |
| **Loop closure** | None | Recognizes a revisited place and pulls the whole trajectory into agreement (pose graph) |
| **Saved maps** | Trivial: we already record `runs/<ts>-agent.sensors/` and could dump the voxel set. But a saved map is useless across power cycles without **relocalization**, since the odom origin resets at boot **[data]** | A saved map plus the ability to relocalize into it next session |
| **Occupancy grid** | Not built, but easy: project voxels in a height band (say 0.1–0.6 m above floor) onto a 2D grid. This is an hour's work **[guess]** | SLAM Toolbox emits `OccupancyGrid` directly, which plugs into Nav2 |

**How much drift we'd be fighting:**

- **Heading:** we can measure one thing **[data]**. During straight forward moves, travel direction in odom plus IMU heading should give a constant (the IMU's start yaw in odom).
  - 11-13 run: 10 estimates over 155 s, ranging 28.0–33.3°, mean ~30°, **no trend** (31.9° at step 5, 30.8° at step 41).
  - 11-15 run: 4 estimates over 107 s, ranging 65.7–70.4°.
  - So IMU and lidar odometry agree to ±2.5° with no detectable rotation drift over 2–3 minutes. That spread is gait wobble, not drift. This is *relative* drift between the two sensors, not absolute drift.
- **Position:** **we cannot measure it from our logs.** There's no ground truth, the runs are short (2.6 and 1.8 min), and the area covered is tiny. The 11-13 run's bounding box is 1.3 m × 1.1 m with 6.7 m of path. The 11-15 telemetry froze mid-run.
- **Extrapolating to 5–10 minutes in one room [guess]:** a lidar-inertial odometry inside a 6.4 m sensor window, in a room smaller than that window, is matching against nearly the same walls the whole time. That's close to the best case for odometry. Expect a **few cm to ~0.2 m** of position error and a few degrees of heading, enough to thicken or slightly double walls, not to wreck the map. Community reports of *metre-scale* drift on L1 Go2s concern saved-map localization, not this odometry [src 15]. One user measured <1 mm over 12 s *stationary* on a related topic [src 14], which says little about walking.
- **What would change this:** the dog leaving the room, long featureless corridors, or the glass walls in our lab (11-13 log). Lidar handles glass badly **[guess]**.

**Answer:** for one room over 5–10 minutes, SLAM's only real contribution is loop closure. Whether we need it depends on a drift number we don't have yet. The occupancy grid doesn't need SLAM. A saved map is only worth having with relocalization, and nothing in the current goals (agent decisions, logged reasoning) uses either.

---

## 3. Which SLAM, given one WebRTC client

### (a) In-process, no ROS

**What it takes:**
- `pip install kiss-icp` (odometry) or `pip install kiss-slam` (KISS-ICP plus MapClosures loop closure plus pose-graph optimization; MIT; IROS 2025) [src 7, 8]. cp312 manylinux wheels exist **[data: PyPI]**.
- **Dependency conflict [data]:** `map_closures` 2.2.0 pins `numpy<2.3`, `pydantic<2.14` and `scipy>=1.14`. Our venv has numpy 2.5.4 (rerun needs ≥2), pydantic 2.14.3 (used by the Anthropic SDK) and SciPy 1.11.4. Installing it into our venv would downgrade core packages. **It needs its own venv**, run offline on recorded sidecars or as a subprocess.
- KISS-SLAM documents a **CLI over datasets** (`kiss_slam_pipeline`). Its Python API is described as for development and not documented [src 8]. **Online, incremental use from our loop is unproven [guess].**

**What it gives:** real loop closure in a pip package. Of everything we looked at, this is the only one that's realistic here (see the comparison below).

**What breaks or is weak:**
- KISS-ICP expects raw, sensor-frame sweeps. We'd feed it 6.4 m voxel windows already registered with the dog's odometry, transformed back to body frame. Re-running ICP on that mostly reproduces the dog's own odometry, so **KISS-ICP alone adds no information**.
- The useful part is MapClosures, which matches density images of local maps. It should work on voxel maps, but that's **[guess]**: it's never been tested on Go2 voxel data that we know of.
- No occupancy grid, Nav2 or relocalization out of the box.

### (b) Bridge: our process stays the single client and republishes to ROS 2 for SLAM Toolbox

**What it takes:**
- Finish the abandoned Jazzy install.
- Use `rclpy` inside our asyncio process, or a sidecar fed over a local socket.
- Publish `/odom` and TF (odom → base_link from `robot_pose`), plus `PointCloud2` from the voxel window.
- Run `pointcloud_to_laserscan` with a height band to make a `LaserScan` [src 11].
- Configure SLAM Toolbox, then view in RViz or Foxglove.
- This is the same pipeline `go2_ros2_sdk` uses (it launches `pointcloud_to_laserscan` and SLAM Toolbox) [src 6].

**What it gives:**
- Mature 2D loop closure.
- `OccupancyGrid`.
- Saved `.posegraph` and `.pgm` maps, with localization mode for relocalizing.
- A direct path to Nav2.

**What breaks or is weak:**
- **The "scan" is synthetic.** It's sliced from an already-fused 6.4 m window, so its maximum range is about 3.2 m from the dog if the window is centred on it **[guess]**. It also isn't a real sweep: occluded space stays "occupied" from earlier frames. SLAM Toolbox's scan matcher assumes real scans, and the forum reports of maps cut off or no map at all with this converter are about exactly this setup [src 11].
- We'd fight TF timing between WebRTC callbacks and ROS time.
- WSL2 DDS should be fine on localhost **[guess]**.
- Every bug in a second runtime lands inside our asyncio process.
- `go2_ros2_sdk`'s CI targets Ubuntu 22.04 with Humble, Iron and Rolling, not Jazzy on 24.04 [src 6].
- Its SLAM status conflicts between upstream ("not working" in one snapshot) and forks ("complete") [src 6, 13].

### (c) All-ROS: the agent becomes a ROS 2 node on top of go2_ros2_sdk

**What it takes:**
- Jazzy install.
- `go2_ros2_sdk` holds the WebRTC connection; the agent subscribes to camera, odom and scan and publishes `cmd_vel`.
- Rewrite `agent.py`'s tool layer against ROS topics.

**What it gives:** everything in (b), plus Nav2, Foxglove, and community support for this exact robot.

**What breaks:** we throw away, or have to port and re-verify, every hard-won fix in `robot.py` and `nav.py`:
- joystick yaw sign (rx+ turns right)
- the single frame pump and its teardown
- the closed-loop IMU turns with the wrong-way abort
- the three stops: ESC, API failure, telemetry loss
- avoidance-path routing
- the `drop_block` history pruning

We'd also lose control of the exact wire commands, and debugging would go through someone else's driver on an unsupported distro. That's weeks, for a proof of concept whose research goal is the agent's decisions, not mapping **[guess on effort]**.

### Non-ROS packages that claim real loop closure

| Package | Loop closure | Installable here? | Fit for our data |
|---|---|---|---|
| **KISS-SLAM / MapClosures** | Yes, automatic (density-map place recognition plus pose graph) [src 7, 9] | **Yes**, pip, in a separate venv because of the pins **[data]** | Plausible. Works on local maps, not raw scans **[guess]** |
| **GLIM** | Factor-graph global mapping. *Automatic* loop detection lives in `glim_ext`; the gallery shows manual loop closing [src 10] | C++, PPA for 24.04 (gtsam_points). CUDA optional. Core installs without ROS but the main apps are `glim_ros2` [src 10] | Poor: designed for raw range scans plus IMU, and we have neither raw sweeps nor a high-rate IMU **[guess]** |
| **RTAB-Map standalone** | Yes, mature | C++ build from source. **No pip package or official Python bindings found** [src 12] | Would need a C++ shim to feed it. Heavy |
| **Cartographer** | Yes (2D/3D) | C++ library. The upstream README says it's no longer actively maintained [src 16] | No |
| **Open3D** | Pose-graph optimization only (`global_optimization`). Loop *detection* is up to you [src 17] | pip (0.20 has cp312 wheels) **[data]** | It's the toolbox under a do-it-yourself loop closer, not a SLAM system |

---

## 4. Recommendation

**Path (a), in-process, with this scope:** no SLAM package in the live loop yet. Keep accumulating the dog's own odometry and voxels in Rerun. Add loop closure only if measured drift justifies it, and then use **KISS-SLAM/MapClosures in its own venv, offline on the recorded `.sensors/` sidecars**, writing a corrected trajectory that `viz.py` can replay.

**Why:**
1. **The one-client constraint stops being a problem.** Nothing else talks to the dog, so the agent and its stops stay exactly as verified.
2. **The dog already gives us lidar-inertial odometry.** The marginal value of SLAM in one room is loop closure alone, and our only drift measurement (heading, ±2.5°, no trend) suggests it's small.
3. **Path (b) adds a ROS runtime to feed SLAM Toolbox a synthetic scan** made from already-fused data. That's its weakest input, at the highest cost.
4. **Path (c) trades a verified control stack** for someone else's, on an unsupported distro.

**What we give up:**
- **The occupancy grid:** no ready-made `OccupancyGrid`. We'd build our own 2D projection, which is easy but ours to maintain.
- **Live correction:** no relocalization into a saved map across power cycles, and no live loop-corrected map during a run. Correction would be after the fact, until KISS-SLAM's undocumented Python API proves usable online.
- **ROS tooling:** no Nav2, and no ROS community tooling. If the project later wants autonomous navigation to a map coordinate, path (b) becomes worth its cost, and this decision should be revisited.

**First concrete step (one dog session, read-only from the laptop):**

1. **Record-only connection plus probe.** Add a `./run.sh record` mode that connects, records the same `.sensors/` sidecar as `--viz`, and sends **no motion commands**. In the same connection, subscribe read-only to `rt/uslam/*`, `rt/mapping/grid_map` and `rt/lio_sam_ros2/mapping/odometry` for 30 s and report what arrives.
2. **Drive the loop by hand.** The operator drives with the **physical remote**, which isn't a WebRTC client so it doesn't compete for the connection **[guess: expected from how the remote works, to be confirmed]**. The route is a closed loop around the room for 10 minutes, finishing on a **taped start mark** facing the starting direction.
3. **Measure the drift** two ways:
   - the `robot_pose` offset between start and finish, against the tape mark as ground truth
   - whether walls are doubled in the replayed Rerun map
4. **Decide:** under ~10 cm and a few degrees, stop and don't add SLAM. Over that, run KISS-SLAM offline on that same recording and compare.

If step 1 finds the dog publishing `rt/uslam` or `rt/mapping/grid_map` on our Air, the dog is doing SLAM itself, and the right move is to visualize that instead of any of the above.

---

## Sources

1. Foxglove pricing: https://www.foxglove.dev/pricing
2. Foxglove SDK, WebSocket server: https://docs.foxglove.dev/docs/sdk/websocket-server and https://docs.foxglove.dev/docs/getting-started/python
3. Foxglove 2.0, integrated UI, new pricing and open-source changes: https://discourse.openrobotics.org/t/foxglove-2-0-integrated-ui-new-pricing-and-open-source-changes/36583 ; ROS 2 docs, Visualizing ROS 2 data with Foxglove: https://docs.ros.org/en/kilted/Related-Projects/Visualizing-ROS-2-Data-With-Foxglove.html
4. Lichtblick docs: https://lichtblick-suite.github.io/docs
5. Rerun, limit RAM: https://rerun.io/docs/howto/limit-ram ; `serve_web` reference: https://ref.rerun.io/docs/rust/stable/rerun_bindings/python_bridge/fn.serve_web.html
6. go2_ros2_sdk README: https://github.com/abizovnuralem/go2_ros2_sdk
7. KISS-SLAM paper (IROS 2025): https://arxiv.org/pdf/2503.12660
8. KISS-SLAM repo / PyPI: https://github.com/PRBonn/kiss-slam , https://pypi.org/project/kiss-slam/
9. MapClosures: https://github.com/PRBonn/MapClosures
10. GLIM: https://github.com/koide3/glim , https://koide3.github.io/glim/installation.html
11. pointcloud_to_laserscan: https://docs.ros.org/en/iron/p/pointcloud_to_laserscan ; cut-off map report: https://robotics.stackexchange.com/questions/116936/map-is-being-cut-off-in-slam-toolbox-using-pointcloud-to-laserscan
12. RTAB-Map installation wiki: https://github.com/introlab/rtabmap/wiki/Installation
13. go2_ros2_sdk fork with SLAM marked complete: https://github.com/robot-com-projects/go2_ros2_sdk
14. Go2-W odometry thread: https://forum.mybotshop.de/t/unitree-go2-w-ros2-odometry-and-topic-availability-issues/1831
15. Go2 L1 saved-map localization thread: https://forum.mybotshop.de/t/unitree-go2-l1-saved-map-localization-only-no-slam/1789
16. Cartographer: https://github.com/cartographer-project/cartographer
17. Open3D multiway registration: https://www.open3d.org/docs/latest/tutorial/pipelines/multiway_registration.html
