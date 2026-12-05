"""Live sensor plumbing shared by agent.py and record.py. No Rerun import.

  Recorder   sensor sidecar runs/<ts>-<script>.sensors/ for replay without the dog:
               poses.jsonl   t, p xyz, q xyzw, src (robot_pose | sportmodestate), ~10 Hz
               imu.jsonl     t, rpy, gyro, acc, q, range_obstacle - every rt/lf/sportmodestate message (~20 Hz)
               cam/<ms>.jpg  640 px, ~2 Hz
               lidar/<ms>.npz  k int16 voxel indices, res metres, ~1 Hz (points = k * res, odom)
  LiveFeed   background tasks feeding pose / camera / lidar into any of:
             a DriftTracker, a VoxelMap, a Recorder, a viz.Viz, a ranging.Ranger (all optional);
             with a viz and a vision.Vision, YOLO boxes + lidar distance on the camera

Never sends a command to the dog. Any error in here is printed once and
ignored, so recording or visualization can't stop a run. Everything runs on
the asyncio loop beside the motion loops, so per-message work is kept small
(JPEG encoding goes to a thread).
"""
import asyncio
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

from mapping import quat_yaw, voxel_keys

CAM_HZ = 5            # camera into the viewer
CAM_REC_HZ = 2        # camera into the sidecar
POSE_HZ = 10
LIDAR_REC_HZ = 1
OBJECTS_HZ = 2        # YOLO overlay on the viewer's camera (with --viz and a vision.Vision)
CAM_WIDTH = 640


def frame_to_jpeg(frame, width=CAM_WIDTH, quality=75):
    img = frame.to_image()
    img = img.resize((width, round(img.height * width / img.width)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _rnd(v, n=5):
    try:
        return [round(float(x), n) for x in v]
    except Exception:
        return None


class Recorder:
    """Sensor sidecar next to the run's log, for replay without the dog."""

    def __init__(self, folder):
        self.dir = Path(folder)
        (self.dir / "cam").mkdir(parents=True, exist_ok=True)
        (self.dir / "lidar").mkdir(parents=True, exist_ok=True)
        self.poses = (self.dir / "poses.jsonl").open("a")
        self.imu_f = (self.dir / "imu.jsonl").open("a")
        self.last = {"cam": 0.0, "lidar": 0.0}
        self.n = {"pose": 0, "imu": 0, "cam": 0, "lidar": 0}

    def pose(self, t, xyz, q, src=None):
        self.poses.write(json.dumps({"t": round(t, 3), "p": [round(v, 4) for v in xyz],
                                     "q": [round(v, 5) for v in q], "src": src}) + "\n")
        self.n["pose"] += 1

    def imu(self, t, state):
        imu = state.get("imu_state") or {}
        self.imu_f.write(json.dumps({"t": round(t, 3), "rpy": _rnd(imu.get("rpy")),
                                     "gyro": _rnd(imu.get("gyroscope")),
                                     "acc": _rnd(imu.get("accelerometer")),
                                     "q": _rnd(imu.get("quaternion")),
                                     "range_obstacle": _rnd(state.get("range_obstacle"), 3)}) + "\n")
        self.n["imu"] += 1

    def camera(self, t, jpeg):
        if t - self.last["cam"] >= 1.0 / CAM_REC_HZ:
            self.last["cam"] = t
            (self.dir / "cam" / f"{int(t * 1000)}.jpg").write_bytes(jpeg)
            self.n["cam"] += 1

    def lidar(self, t, points, res):
        if t - self.last["lidar"] >= 1.0 / LIDAR_REC_HZ:
            self.last["lidar"] = t
            keys = voxel_keys(points, res).astype(np.int16)
            np.savez_compressed(self.dir / "lidar" / f"{int(t * 1000)}.npz", k=keys, res=np.float32(res))
            self.n["lidar"] += 1

    def close(self):
        self.poses.close()
        self.imu_f.close()


class LiveFeed:
    """Pose always (for the drift readout); camera when a viewer or recorder
    wants it; lidar only if start(lidar=True)."""

    def __init__(self, robot, nav, viz=None, recorder=None, vmap=None, drift=None, ranger=None,
                 vision=None):
        self.robot, self.nav, self.viz, self.rec = robot, nav, viz, recorder
        self.ranger, self.vision = ranger, vision
        self.vmap = viz.vmap if viz is not None else vmap
        self.drift = drift
        self.tasks = []
        self.errors = set()
        self.lidar_msgs = 0
        self.lidar_meta = None
        self.stopped = False      # the driver keeps calling on_lidar after stop(); ignore it
        self.lidar_on = False

    def _err(self, where, e):
        if where not in self.errors:
            self.errors.add(where)
            sys.stdout.write(f"\r\033[K[feed] {where}: {type(e).__name__}: {e} (ignored)\n")

    def on_lidar(self, points, meta):
        if self.stopped:
            return
        try:
            t = time.time()
            res = meta.get("resolution") or 0.05
            self.lidar_msgs += 1
            if self.ranger is not None:
                self.ranger.on_lidar(points, res)
            if self.lidar_meta is None:
                self.lidar_meta = {"frame_id": meta.get("frame_id"), "resolution": res,
                                   "points_first_msg": len(points)}
                if self.viz:
                    self.viz.event(t, f"lidar: frame_id={meta.get('frame_id')!r} res={res} "
                                      f"{len(points)} pts/msg", level="DEBUG")
            if self.viz:
                self.viz.lidar(t, points, res)            # adds to the shared VoxelMap
            elif self.vmap is not None:
                self.vmap.add(points, res)
            if self.rec:
                self.rec.lidar(t, points, res)
        except Exception as e:
            self._err("lidar", e)

    def on_state(self, d):
        """sportmodestate tap (via Nav.state_tap - never subscribe twice)."""
        try:
            if self.rec:
                self.rec.imu(time.time(), d)
        except Exception as e:
            self._err("imu", e)

    async def _camera(self):
        seen = None
        hz = CAM_HZ if self.viz else CAM_REC_HZ
        while True:
            await asyncio.sleep(1.0 / hz)
            try:
                f, ft = self.robot.frame, self.robot.frame_t
                if f is None or ft == seen:
                    continue
                seen = ft
                jpeg = await asyncio.to_thread(frame_to_jpeg, f)   # ~20 ms; keep it off the loop
                if self.viz:
                    self.viz.camera(ft, jpeg)
                if self.rec:
                    self.rec.camera(ft, jpeg)
            except Exception as e:
                self._err("camera", e)

    async def _pose(self):
        while True:
            await asyncio.sleep(1.0 / POSE_HZ)
            try:
                p = self.nav.pose3()
                if p is None:
                    continue
                t = time.time()
                xyz, q = p
                if self.vmap is not None:
                    self.vmap.body_z, self.vmap.body_xy = xyz[2], (xyz[0], xyz[1])   # floor reference
                if self.drift:
                    self.drift.update(t, xyz[0], xyz[1], quat_yaw(q))
                if self.viz:
                    self.viz.pose(t, xyz, q)
                if self.rec:
                    self.rec.pose(t, xyz, q, self.nav.pose_source())
            except Exception as e:
                self._err("pose", e)

    async def _objects(self):
        """Detect on the latest frame at OBJECTS_HZ and draw it in the viewer.
        The detected frame itself is logged with its boxes, so they line up.
        Without a measured FOV the boxes carry labels but no distance."""
        from vision import FovNotMeasured
        seen = None
        while True:
            await asyncio.sleep(1.0 / OBJECTS_HZ)
            try:
                f, ft = self.robot.frame, self.robot.frame_t
                if f is None or ft == seen:
                    continue
                seen = ft
                try:
                    objs, w = await asyncio.to_thread(self.vision.objects_now, f)
                except FovNotMeasured:
                    objs, w = await asyncio.to_thread(self.vision.labels_only, f)
                jpeg = await asyncio.to_thread(frame_to_jpeg, f)
                self.viz.objects(ft, objs, w, jpeg)
            except Exception as e:
                self._err("objects", e)

    def start_lidar(self):
        """Switch the lidar stream on (idempotent). Called at start with
        --map/--viz, otherwise on the first tool call that needs a distance."""
        if not self.lidar_on:
            self.lidar_on = True
            self.robot.start_lidar(self.on_lidar)

    def start(self, lidar=False):
        if lidar:
            self.start_lidar()
        if self.rec:
            self.nav.state_tap = self.on_state
        self.tasks = [asyncio.ensure_future(self._pose())]
        if self.viz or self.rec:
            self.tasks.append(asyncio.ensure_future(self._camera()))
        if self.viz and self.vision:
            self.tasks.append(asyncio.ensure_future(self._objects()))

    async def stop(self):
        self.stopped = True
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        self.tasks = []
        self.nav.state_tap = None
        self.robot.lidar_cb = None
        if self.rec:
            self.rec.close()
