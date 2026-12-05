"""Simulated Go2 for the tests: real Nav + Ranger on a kinematic body with the real dog's
quirks (12-04): yaw dead band (more standing than walking), small lateral commands ignored,
heading drift while walking, gait sway, velocity lag, 7 Hz lidar of 5 cm voxels. Records the
true minimum clearance between the body outline and the walls (collision check)."""
import asyncio
import math
import random
import sys
import time

import numpy as np

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))
from nav import Nav                       # noqa: E402
from ranging import Ranger, BODY_LENGTH_M, BODY_WIDTH_M, _sample  # noqa: E402
from gap_pass import GapPass              # noqa: E402

LAG = 0.25            # velocity time constant, s
SPEED_GAIN = 0.85     # real speed / commanded
Z_DEAD_STAND, Z_DEAD_WALK = 0.22, 0.2
LAT_DEAD = 0.15
DRIFT_DEG_S = 1.5     # yaw drift while walking forward
SWAY_M, SWAY_HZ = 0.015, 2.0


class FakeRobot:
    def __init__(self):
        self.cmd = (0.0, 0.0, 0.0)

    def drive(self, x, y, z):
        self.cmd = (x, y, z)

    def rate_hz(self):
        return 10


class World:
    @staticmethod
    def _samp(box, step=0.025):
        x0, x1, y0, y1, z0, z1 = box
        xs = np.arange(x0, x1 + 1e-9, step) if x1 > x0 else np.array([x0])
        ys = np.arange(y0, y1 + 1e-9, step) if y1 > y0 else np.array([y0])
        zs = np.array([z for z in (0.0, 0.05, 0.3, 0.6, 0.9, 1.15) if z0 <= z <= z1])
        return np.stack(np.meshgrid(xs, ys, zs), -1).reshape(-1, 3)

    def __init__(self, door_w, door_c=0.0, box_after=False, wall_x=1.5):
        boxes = [(wall_x, wall_x + 0.1, -3.0, door_c - door_w / 2, 0, 1.2),
                 (wall_x, wall_x + 0.1, door_c + door_w / 2, 3.0, 0, 1.2),
                 (-2.0, 4.0, 3.0, 3.0, 0, 1.2), (-2.0, 4.0, -3.0, -3.0, 0, 1.2)]
        if box_after:
            boxes.append((wall_x + 0.7, wall_x + 1.0, door_c - 0.2, door_c + 0.2, 0, 0.5))
        self.pts = np.concatenate([self._samp(b) for b in boxes])
        band = (self.pts[:, 2] >= 0.15) & (self.pts[:, 2] <= 1.0)
        self.obst = self.pts[band][:, :2]


class Sim:
    def __init__(self, world, x, y, yaw_deg, seed):
        self.w = world
        self.x, self.y, self.yaw = x, y, math.radians(yaw_deg)
        self.v = np.zeros(3)
        self.robot = FakeRobot()
        self.quit = asyncio.Event()
        self.nav = Nav(self.robot, self.quit)
        self.ranger = Ranger(self.nav)
        self.rng = random.Random(seed)
        self.t0 = time.monotonic()
        self.min_clear = 9.0
        self.collided = False

    def body_clear(self):
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        dx, dy = self.w.obst[:, 0] - self.x, self.w.obst[:, 1] - self.y
        a, b = dx * c + dy * s, -dx * s + dy * c
        ea = np.maximum(np.abs(a) - BODY_LENGTH_M / 2, 0)
        eb = np.maximum(np.abs(b) - BODY_WIDTH_M / 2, 0)
        d = np.hypot(ea, eb)
        inside = (np.abs(a) <= BODY_LENGTH_M / 2) & (np.abs(b) <= BODY_WIDTH_M / 2)
        return 0.0 if inside.any() else float(d.min())

    def publish(self):
        sway = SWAY_M * math.sin(2 * math.pi * SWAY_HZ * (time.monotonic() - self.t0)) * (np.linalg.norm(self.v[:2]) > 0.02)
        px = self.x - math.sin(self.yaw) * sway + self.rng.gauss(0, 0.005)
        py = self.y + math.cos(self.yaw) * sway + self.rng.gauss(0, 0.005)
        yaw = self.yaw + self.rng.gauss(0, 0.003)
        self.nav._on_state({"data": {"imu_state": {"rpy": [0, 0, yaw]}, "position": [px, py, 0]}})
        self.nav._on_pose({"data": {"pose": {"position": {"x": px, "y": py, "z": 0.3},
                                             "orientation": {"x": 0, "y": 0, "z": math.sin(yaw / 2), "w": math.cos(yaw / 2)}}}})

    async def physics(self):
        dt, last_lidar = 0.02, 0.0
        while not self.quit.is_set():
            x, y, z = self.robot.cmd
            walking = abs(x) > 0.03 or abs(y) > 0.03
            zd = Z_DEAD_WALK if walking else Z_DEAD_STAND
            tgt = np.array([x * SPEED_GAIN, (y * SPEED_GAIN if abs(y) >= LAT_DEAD else 0.0),
                            (z if abs(z) >= zd else 0.0) + (math.radians(DRIFT_DEG_S) if abs(x) > 0.03 else 0.0)])
            self.v += (tgt - self.v) * dt / LAG
            c, s = math.cos(self.yaw), math.sin(self.yaw)
            self.x += (self.v[0] * c - self.v[1] * s) * dt
            self.y += (self.v[0] * s + self.v[1] * c) * dt
            self.yaw += self.v[2] * dt
            cl = self.body_clear()
            self.min_clear = min(self.min_clear, cl)
            self.collided |= cl <= 0.0
            self.publish()
            now = time.monotonic()
            if now - last_lidar > 1 / 7:
                last_lidar = now
                m = (np.abs(self.w.pts[:, 0] - self.x) < 3.2) & (np.abs(self.w.pts[:, 1] - self.y) < 3.2)
                self.ranger.on_lidar(self.w.pts[m], 0.05)
            await asyncio.sleep(dt)



async def ready(self):
    """Start the physics and wait for a fresh pose and lidar (the old harness raced this)."""
    self.task = asyncio.ensure_future(self.physics())
    for _ in range(200):
        await asyncio.sleep(0.05)
        if self.nav.pose_ok() and self.nav.pose_q is not None and self.ranger.msgs > 1:
            break
    self.nav.yaw0 = self.nav.yaw
    return self


async def stop(self):
    self.quit.set()
    await self.task


Sim.ready = ready
Sim.stop = stop
