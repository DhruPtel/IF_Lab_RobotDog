"""Ranging: measured distances from the lidar instead of guesses from the camera.

Source: the LATEST rt/utlidar/voxel_map_compressed message only (the dog's
own fused 6.4 m x 6.4 m window around itself, odom frame), projected with
mapping.occupancy_grid. Not the accumulated VoxelMap: that one keeps people
and moved chairs forever. Consequences:
  - max range is the window edge, about 3 m from the dog (less behind it)
  - the lidar faces forward, so bearings behind the dog only show what the
    window still remembers from earlier. None behind him does NOT mean clear.
  - only obstacles OBSTACLE_BAND_M above the floor count: lower (cables,
    thresholds) or higher (table tops above 1 m) things are invisible, and
    glass mostly is too.

Geometry works on occupied cell CENTRES (each one a voxelised lidar return),
so every distance is +-res/2 (2.5 cm). Distances are from the dog's body
centre (the odom position), not its nose.

Bearing convention in this module: degrees relative to the dog's heading,
0 = straight ahead, POSITIVE = LEFT (counter-clockwise, same as odom yaw).
agent.py's tools flip the sign so they match its turn() (positive = right).

  Snapshot(points, res, x, y, yaw)   pure geometry on one lidar window
  Ranger(nav)                        live: latest lidar + Nav pose -> Snapshot

`python ranging.py` runs the synthetic-room check (no dog needed).
"""
import math
import time

import numpy as np

from mapping import OBSTACLE_BAND_M, OCCUPIED, occupancy_grid, quat_yaw, voxel_keys, wrap_deg

# ─── Configuration ───────────────────────────────────────────────────
BODY_LENGTH_M = 0.70     # Go2 spec 700 x 310 x 400 mm (standing)
BODY_WIDTH_M = 0.36     # 0.31 m body (spec) but the legs splay wider when walking: at 0.31 his back
                        # legs scraped door frames (12-04: 3 passes stopped at 0.000-0.002 m side clearance)
SIDE_MARGIN_M = 0.03     # per side, for gait sway; clearance corridor = 0.36 + 2*0.03 = 0.42 m
GAP_PROBE_M = 1.5        # gap_width looks this far to each side (gaps up to ~3 m)
LIDAR_STALE_S = 2.0      # refuse to measure from a lidar window older than this
# ─────────────────────────────────────────────────────────────────────

CORRIDOR_M = BODY_WIDTH_M + 2 * SIDE_MARGIN_M


class RangingUnavailable(Exception):
    """No fresh lidar window or no pose: nothing to measure from."""


class Snapshot:
    """One lidar window + the dog's pose, ready to query. Cheap to build
    (one occupancy_grid call on ~20k points)."""

    def __init__(self, points, res, x, y, yaw, body_z=None):
        self.res = float(res)
        self.x, self.y, self.yaw = float(x), float(y), float(yaw)
        keys = voxel_keys(points, self.res)
        img, meta = occupancy_grid(keys, self.res, band=OBSTACLE_BAND_M, body_z=body_z, body_xy=(self.x, self.y))
        if img is None:
            raise RangingUnavailable("lidar window has too few points to build a grid")
        self.meta = meta
        rows, cols = np.nonzero(img == OCCUPIED)
        ox, oy = meta["origin_xy"]
        cx = ox + (cols + 0.5) * self.res
        cy = oy + (meta["height"] - 1 - rows + 0.5) * self.res
        # dog frame: a = along heading, b = to the left
        dx, dy = cx - self.x, cy - self.y
        c, s = math.cos(yaw), math.sin(yaw)
        a, b = dx * c + dy * s, -dx * s + dy * c
        inside = (np.abs(a) <= BODY_LENGTH_M / 2) & (np.abs(b) <= BODY_WIDTH_M / 2)
        self.a_all, self.b_all = a, b          # unfiltered, for gap_pass's contact check
        self.a, self.b = a[~inside], b[~inside]
        self.r = np.hypot(self.a, self.b)
        self.theta = np.degrees(np.arctan2(self.b, self.a))      # bearing of each cell, +left
        self.bounds = (ox, oy, ox + meta["width"] * self.res, oy + meta["height"] * self.res)

    def _rotate(self, bearing_deg):
        """Cells in a frame whose +u points along bearing_deg, +v to its left."""
        t = math.radians(bearing_deg)
        c, s = math.cos(t), math.sin(t)
        return self.a * c + self.b * s, -self.a * s + self.b * c

    def window_edge(self, bearing_deg):
        """Distance from the dog to the edge of the lidar window along bearing."""
        t = self.yaw + math.radians(bearing_deg)
        dx, dy = math.cos(t), math.sin(t)
        x0, y0, x1, y1 = self.bounds
        ts = []
        for d, p, lo, hi in ((dx, self.x, x0, x1), (dy, self.y, y0, y1)):
            if abs(d) > 1e-9:
                ts.append(max((lo - p) / d, (hi - p) / d))
        return max(0.0, min(ts))

    def range_at(self, bearing_deg, fov_deg=10):
        """Distance (m, from body centre) to the nearest occupied cell in the
        fov_deg-wide sector centred on bearing_deg, or None if the sector is
        empty out to the window edge. fov_deg=0 is a single ray."""
        if not len(self.r):
            return None
        half = fov_deg / 2 + np.degrees(np.arctan2(self.res / 2, self.r))   # + the cell's own size
        hit = np.abs(wrap_deg(self.theta - bearing_deg)) <= half
        return round(float(self.r[hit].min()), 3) if hit.any() else None

    def hit(self, bearing_deg, fov_deg=10, origin_a=0.0):
        """Nearest occupied cell in a sector seen from a point origin_a metres
        ahead of the body centre (the camera, for vision.py). Returns
        {distance_m, bearing_deg} from the BODY CENTRE, or None."""
        a = self.a - origin_a
        r = np.hypot(a, self.b)
        if not len(r):
            return None
        th = np.degrees(np.arctan2(self.b, a))
        half = fov_deg / 2 + np.degrees(np.arctan2(self.res / 2, np.maximum(r, 1e-6)))
        m = np.abs(wrap_deg(th - bearing_deg)) <= half
        if not m.any():
            return None
        i = np.flatnonzero(m)[np.argmin(r[m])]
        return {"distance_m": round(float(self.r[i]), 3), "bearing_deg": round(float(self.theta[i]), 1)}

    def ranges(self, step_deg=15):
        """{bearing: metres or None} for a full circle, each value the minimum
        over a step_deg-wide sector, so the sectors tile 360 deg with no gaps."""
        n = int(round(360 / step_deg))
        return {wrap_deg(i * step_deg): self.range_at(wrap_deg(i * step_deg), step_deg)
                for i in range(n)}

    def nearest_obstacle(self):
        """(bearing_deg, metres) of the closest occupied cell, or None."""
        if not len(self.r):
            return None
        i = int(np.argmin(self.r))
        return round(float(self.theta[i]), 1), round(float(self.r[i]), 3)

    def clearance(self, bearing_deg):
        """How far the NOSE can walk along bearing_deg (after turning to face
        it) before the body, CORRIDOR_M wide, touches an occupied cell.
        None if the corridor is empty out to the window edge."""
        u, v = self._rotate(bearing_deg)
        hit = (u > 0) & (np.abs(v) <= CORRIDOR_M / 2)
        if not hit.any():
            return None
        return round(max(0.0, float(u[hit].min()) - BODY_LENGTH_M / 2), 3)

    def gap(self, bearing_deg):
        """The narrowest opening the dog's body passes through walking along
        bearing_deg. For each station s on the centre ray, the cells within
        half a body length of s (|u - s| <= BODY_LENGTH_M/2) are the ones
        beside his body when his centre is at s; left/right are the nearest
        of those on each side, within GAP_PROBE_M. Width is left + right,
        i.e. measured perpendicular to the bearing (an opening crossed at an
        angle is narrower by cos(angle), which is what his body sees).

        Returns {width_m, at_m, left_m, right_m, blocked_at_m}; width_m None
        if no station has obstacles on both sides before the ray is blocked."""
        u, v = self._rotate(bearing_deg)
        on_ray = (u > 0) & (np.abs(v) <= self.res / 2)
        blocked = float(u[on_ray].min()) if on_ray.any() else None
        end = (blocked if blocked is not None else self.window_edge(bearing_deg)) - BODY_LENGTH_M / 2
        near = (np.abs(v) <= GAP_PROBE_M) & (u > -BODY_LENGTH_M)
        if blocked is not None:
            near &= u < blocked - self.res     # the blocking obstacle itself is not a side
        u, v = u[near], v[near]
        best = None
        for s in np.arange(0.0, max(end, 0.0) + 1e-9, self.res / 2):
            sl = np.abs(u - s) <= BODY_LENGTH_M / 2
            li, ri = np.flatnonzero(sl & (v > 0)), np.flatnonzero(sl & (v < 0))
            if len(li) and len(ri):
                # innermost cell each side; among near-ties (thick wall: both faces of
                # a jamb) the one nearest the dog, so the jamb line is the entry face
                li = li[v[li] <= v[li].min() + self.res / 2]
                ri = ri[v[ri] >= v[ri].max() - self.res / 2]
                li, ri = li[np.argmin(u[li])], ri[np.argmin(u[ri])]
                w = float(v[li] - v[ri])
                if best is None or w < best[0]:
                    best = (w, float(s), float(v[li]), float(-v[ri]), li, ri)
        rnd = lambda x: None if x is None else round(x, 3)  # noqa: E731
        if best is None:
            return {"width_m": None, "at_m": None, "left_m": None, "right_m": None,
                    "blocked_at_m": rnd(blocked), "left_ab": None, "right_ab": None}
        # the two cells that set the width (the jambs), back in the dog frame (a ahead, b left)
        t = math.radians(bearing_deg)
        c, s_ = math.cos(t), math.sin(t)
        ab = lambda i: (float(u[i] * c - v[i] * s_), float(u[i] * s_ + v[i] * c))  # noqa: E731
        return {"width_m": rnd(best[0]), "at_m": rnd(best[1]), "left_m": rnd(best[2]),
                "right_m": rnd(best[3]), "blocked_at_m": rnd(blocked),
                "left_ab": ab(best[4]), "right_ab": ab(best[5])}

    def to_odom(self, a, b):
        """Dog-frame (a ahead, b left) -> odom (x, y)."""
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        return self.x + a * c - b * s, self.y + a * s + b * c

    def odom_cells(self):
        """All occupied cell centres (incl. any inside the body outline) in odom x, y."""
        return self.to_odom(self.a_all, self.b_all)

    def gap_width(self, bearing_deg):
        return self.gap(bearing_deg)["width_m"]


class Ranger:
    """Live ranging. Feed it lidar with on_lidar() (feed.LiveFeed does);
    every query measures from the latest window and the current Nav pose."""

    def __init__(self, nav):
        self.nav = nav
        self.points = None
        self.res = None
        self.t = 0.0
        self.msgs = 0

    def on_lidar(self, points, res):
        self.points, self.res, self.t = points, res, time.monotonic()
        self.msgs += 1

    def snapshot(self):
        if self.points is None:
            raise RangingUnavailable("no lidar data has arrived")
        age = time.monotonic() - self.t
        if age > LIDAR_STALE_S:
            raise RangingUnavailable(f"latest lidar window is {age:.1f} s old")
        # The voxel map is in the lidar odometry frame: only rt/utlidar/robot_pose
        # (position AND orientation) shares it. Nav.pose3() would fall back to leg
        # odometry + IMU yaw, which have their own origin and zero heading, and the
        # distances/bearings would come out rotated or offset without any error.
        if not (self.nav.pose_ok() and self.nav.pose_q is not None):
            raise RangingUnavailable("no lidar odometry pose (rt/utlidar/robot_pose) - "
                                     "can't place the lidar map relative to the dog")
        (x, y, z), q = self.nav.pose3()
        return Snapshot(self.points, self.res, x, y, quat_yaw(q), body_z=z)

    def range_at(self, bearing_deg, fov_deg=10):
        return self.snapshot().range_at(bearing_deg, fov_deg)

    def ranges(self, step_deg=15):
        return self.snapshot().ranges(step_deg)

    def nearest_obstacle(self):
        return self.snapshot().nearest_obstacle()

    def clearance(self, bearing_deg):
        return self.snapshot().clearance(bearing_deg)

    def gap_width(self, bearing_deg):
        return self.snapshot().gap_width(bearing_deg)

    def dog_ranges(self):
        """The dog's own rt/lf/sportmodestate range_obstacle (4 floats, metres,
        order not documented) and its age in s, or None."""
        r = self.nav.range_obstacle
        if r is None:
            return None
        return [round(v, 3) for v in r], round(time.monotonic() - self.nav.range_obstacle_t, 2)


# ─── synthetic-room check: python ranging.py ─────────────────────────
def _synthetic_room():
    """Boxes (x0, x1, y0, y1, z0, z1), true geometry, floor at z = 0.
    6 x 5 m room, an interior wall at x = 1.5 with a 0.80 m door
    (y 0.2..1.0), a table top, plus a 5 cm cable and a 1.3 m lamp that
    must NOT count (outside OBSTACLE_BAND_M)."""
    return {
        "east wall": (3.0, 3.0, -2.5, 2.5, 0, 1.6), "west wall": (-3.0, -3.0, -2.5, 2.5, 0, 1.6),
        "north wall": (-3.0, 3.0, 2.5, 2.5, 0, 1.6), "south wall": (-3.0, 3.0, -2.5, -2.5, 0, 1.6),
        "door wall S": (1.5, 1.5, -2.5, 0.2, 0, 1.6), "door wall N": (1.5, 1.5, 1.0, 2.5, 0, 1.6),
        "table top": (-1.6, -1.0, -2.0, -1.4, 0.6, 0.75),
        "cable": (-2.0, 0.5, 1.6, 1.6, 0.0, 0.05), "lamp": (-0.5, -0.3, -0.5, -0.3, 1.3, 1.4),
    }


def _sample(box, step=0.025):
    x0, x1, y0, y1, z0, z1 = box
    ax = [np.arange(lo, hi + 1e-9, step) if hi > lo else np.array([lo]) for lo, hi in ((x0, x1), (y0, y1), (z0, z1))]
    return np.stack(np.meshgrid(*ax), -1).reshape(-1, 3)


def _truth(dog, yaw, cloud):
    """Ground truth from the dense true geometry (2.5 cm samples), not the
    grid: obstacle-band points in the dog frame, inside the same window."""
    x, y = dog
    m = (cloud[:, 2] >= OBSTACLE_BAND_M[0]) & (cloud[:, 2] <= OBSTACLE_BAND_M[1])
    m &= (np.abs(cloud[:, 0] - x) < 3.2) & (np.abs(cloud[:, 1] - y) < 3.2)
    dx, dy = cloud[m, 0] - x, cloud[m, 1] - y
    c, s = math.cos(yaw), math.sin(yaw)
    return dx * c + dy * s, -dx * s + dy * c


def _selftest():
    boxes = _synthetic_room()
    room = np.concatenate([_sample(b) for b in boxes.values()]
                          + [_sample((-3, 3, -2.5, 2.5, 0, 0), 0.05)])          # floor
    off = np.array([0.4, 0.3, -0.3])          # odom origin is not the room origin, like the real dog
    res = 0.05

    def show(label, got, true, tol):
        ok = (got is None and true is None) or (got is not None and true is not None and abs(got - true) <= tol)
        f = lambda v: "None" if v is None else f"{v:6.3f}"  # noqa: E731
        print(f"  {label:<34} got {f(got)}   true {f(true)}   {'ok' if ok else 'MISMATCH'}")
        return ok

    allok = True
    for dog, yaw_deg in (((0.0, 0.6), 0.0), ((0.0, 0.6), 10.0), ((-0.5, -0.8), -35.0)):
        yaw = math.radians(yaw_deg)
        win = room[(np.abs(room[:, 0] - dog[0]) < 3.2) & (np.abs(room[:, 1] - dog[1]) < 3.2)]
        snap = Snapshot(win + off, res, dog[0] + off[0], dog[1] + off[1], yaw)
        a, b = _truth(dog, yaw, room)
        r, th = np.hypot(a, b), np.degrees(np.arctan2(b, a))
        print(f"\nDog at room ({dog[0]:+.1f}, {dog[1]:+.1f}), heading {yaw_deg:+.0f} deg (+left), "
              f"odom offset {off[:2].tolist()}  [tolerance = 1 voxel, {res} m]")

        def t_range(bd, fov):
            hit = np.abs(wrap_deg(th - bd)) <= fov / 2 + 0.3
            return float(r[hit].min()) if hit.any() else None

        print(" range_at(bearing, fov=10)")
        for bd in (0, 20, 45, 90, -90, 180):
            allok &= show(f"range_at({bd:+d})", snap.range_at(bd), t_range(bd, 10), res)
        print(" range_at(bearing, fov=0)  single ray")
        for bd in (0, 30):
            allok &= show(f"range_at({bd:+d}, fov=0)", snap.range_at(bd, 0), t_range(bd, 0), res)
        sweep = snap.ranges(45)
        print(" ranges(step_deg=45)")
        for bd, got in sweep.items():
            allok &= show(f"ranges[{bd:+.0f}]", got, t_range(bd, 45), res)
        i = int(np.argmin(r))
        nb, nr = snap.nearest_obstacle()
        print(" nearest_obstacle()")
        allok &= show("  metres", nr, float(r[i]), res)
        ties = th[r <= r[i] + res]                       # equally near points (e.g. both door jambs)
        tb = float(ties[np.argmin(np.abs(wrap_deg(ties - nb)))])
        allok &= show("  bearing deg", nb, tb, max(3.0, math.degrees(res / r[i]) * 2))
        print(f" clearance(bearing)  corridor {CORRIDOR_M:.2f} m, nose {BODY_LENGTH_M / 2} m ahead of centre")
        for bd in (0, 20, 90):
            t = math.radians(bd)
            u, v = a * math.cos(t) + b * math.sin(t), -a * math.sin(t) + b * math.cos(t)
            hit = (u > 0) & (np.abs(v) <= CORRIDOR_M / 2)
            true = max(0.0, float(u[hit].min()) - BODY_LENGTH_M / 2) if hit.any() else None
            allok &= show(f"clearance({bd:+d})", snap.clearance(bd), true, res)
        print(" gap_width(bearing)  door is 0.80 m; crossed at angle A the body sees 0.80*cos(A)")
        door_dir = math.degrees(math.atan2(0.6 - dog[1], 1.5 - dog[0]))   # room bearing to door centre
        for rel in (0.0, 5.0):
            bd = wrap_deg(door_dir - yaw_deg + rel)
            A = math.radians(door_dir + rel)                               # crossing angle vs wall normal
            y_cross = dog[1] + (1.5 - dog[0]) * math.tan(A)
            through = 0.2 <= y_cross <= 1.0
            true = 0.8 * math.cos(A) if through else None
            g = snap.gap(bd)
            allok &= show(f"gap_width({bd:+.1f}) via door", g["width_m"], true, 2 * res)
            print(f"  {'':<34} at {g['at_m']} m, left {g['left_m']}, right {g['right_m']}, "
                  f"blocked at {g['blocked_at_m']}")
        wall = wrap_deg(90 - yaw_deg)                                      # straight at the north wall
        g = snap.gap(wall)
        allok &= show(f"gap_width({wall:+.1f}) at a wall", g["width_m"], None, 0)
        tb = (2.5 - dog[1]) if 2.5 - dog[1] < 3.2 else None
        allok &= show("  blocked at", g["blocked_at_m"], tb, res)
    print("\nALL OK" if allok else "\nSOME MISMATCHES")
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(_selftest())
