"""Map building from the dog's own data: no SLAM.

  VoxelMap        union of rt/utlidar/voxel_map_compressed windows in the odom
                  frame (each message is a 6.4 m x 6.4 m window that moves
                  with the dog; see docs/MAPPING_DECISION.md)
  occupancy_grid  2D projection of the voxels: free floor / obstacle / unknown
  DriftTracker    path length vs straight-line displacement + final pose, for
                  the tape-mark drift test
  export_map      cloud.ply + grid.png + map.json into runs/<ts>-<script>.map/

Everything here is numpy-only and cheap per call, because it runs on the
asyncio loop next to the motion and turn loops.
"""
import json
import math
from datetime import datetime
from pathlib import Path

import numpy as np

# ─── Configuration ───────────────────────────────────────────────────
MAP_MAX_POINTS = 3_000_000   # stop adding past this; a room is ~100-300k voxels
OBSTACLE_BAND_M = (0.15, 0.55)  # height above the floor that counts as an obstacle (12-04: was 1.00; he is
                                # ~0.40 m tall and passes under anything higher - a 0.75-0.9 m overhang
                                # in the doorway stopped him with a clear lane). Used by
                                # the grid, viz and ranging alike. Not 0.10: on the 11-15
                                # recording the floor ahead of him reads 0.10 m high out to
                                # ~1.2 m, which put a phantom wall 0.35 m in front of him.
FLOOR_TOL_VOX = 1            # voxels within this many cells of the floor are "free floor"
# Floor from the dog's own body height (2026-12-04). The old estimate - the most
# populated layer below the median - picked a fake surface UNDER the floor (a
# reflection that slopes from -0.10 m near him to -0.25 m at 2.5 m; the real floor
# is flat at -0.05..+0.05). The real floor's top then read 0.15 m "high" and became
# a wall touching his nose in every lane: he refused doorways that were clear for 2.6 m.
STAND_BODY_Z_M = (0.20, 0.45)  # the floor top is this far below his body (pose z ~0.31 standing)
FLOOR_DENSE_FRAC = 0.5         # a floor layer needs >= this fraction of the densest layer there
FLOOR_NEAR_M = 1.5             # ... counted within this radius of him (elsewhere in the room a
                               # dense layer at +0.10 m made the floor read 10 cm too high)
OBST_SURE_M = 0.20             # an occupied voxel this high above the floor top is an obstacle on its own;
OBST_LOW_MIN = 3               # lower ones need this many in a 3x3-pixel patch (12-04: two lone floor-noise
                               # voxels at +0.10/+0.15 stopped him in a doorway with 2 m clear ahead)
FLOOR_TOP_CLEAR_M = 0.10       # obstacle = at least this far above the floor TOP (its noise reads
                               # up to +0.05); things lower than ~0.12 m are invisible
PATH_STEP_M = 0.05           # path length only grows once he's this far from the last anchor
                             # (filters gait sway, which otherwise inflates the path)
# Grid pixel values: ROS map_server convention, so grid.png opens in ROS tools as-is.
OCCUPIED, FREE, UNKNOWN = 0, 254, 205
# ─────────────────────────────────────────────────────────────────────


def voxel_keys(points, res):
    """Points (metres) -> integer voxel indices, ONE rounding per message.

    The decoder emits index * res + origin, so every point in a message sits
    on one lattice offset by origin/res. When that offset is a half voxel,
    np.round(points / res) breaks each tie by float noise and half-to-even,
    collapsing neighbouring columns: on the 11-15 recording ~28% of the x
    columns of a message vanished, and the grid showed grey stripes. Here
    the lattice offset c (per axis, circular mean of the fractional parts)
    is removed first, the integers are rounded, and round(c) is added back
    once - so every point of the message is shifted by the same <= res/2."""
    v = np.asarray(points, dtype=np.float64) / res
    if len(v) == 0:
        return np.empty((0, 3), dtype=np.int32)
    ang = 2 * np.pi * (v - np.floor(v))
    c = np.arctan2(np.sin(ang).mean(0), np.cos(ang).mean(0)) / (2 * np.pi)   # in (-0.5, 0.5]
    return (np.round(v - c) + np.floor(c + 0.5)).astype(np.int32)


def pack_keys(keys):
    """Nx3 int voxel indices -> N int64 (21 bits per axis, +-1M voxels)."""
    k = keys.astype(np.int64) + (1 << 20)
    return (k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2]


def quat_yaw(q):
    """Yaw (rad, CCW about +z) from an xyzw quaternion."""
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def wrap_deg(d):
    return (d + 180) % 360 - 180


class VoxelMap:
    """Accumulated voxels. add() costs O(points in the message), never
    O(map): new keys are found with hash-set lookups."""

    def __init__(self):
        self.res = None
        self.seen = set()
        self.parts = []           # arrays of new voxel indices, in arrival order
        self._keys = None         # cached concatenation
        self.full = False
        self.messages = 0
        self.body_z = None        # dog's body height in this frame (pose z), set by the feed/viewer
        self.body_xy = None       # ... and where he is (the floor is measured around him)

    def __len__(self):
        return len(self.seen)

    def add(self, points, res):
        """points Nx3 (odom frame, metres). Returns the voxel indices that
        were new in this message (possibly empty), or None if the map is full."""
        if points is None or len(points) == 0:
            return np.empty((0, 3), dtype=np.int32)
        self.messages += 1
        if self.res is None:
            self.res = round(float(res), 6)
        if len(self.seen) >= MAP_MAX_POINTS:
            self.full = True
            return None
        keys = voxel_keys(points, self.res)
        packed, idx = np.unique(pack_keys(keys), return_index=True)
        plist = packed.tolist()
        seen = self.seen
        fresh = np.fromiter((p not in seen for p in plist), dtype=bool, count=len(plist))
        if not fresh.any():
            return np.empty((0, 3), dtype=np.int32)
        seen.update(packed[fresh].tolist())
        new = keys[idx[fresh]]
        self.parts.append(new)
        self._keys = None
        return new

    def keys(self):
        if self._keys is None:
            self._keys = (np.concatenate(self.parts) if self.parts
                          else np.empty((0, 3), dtype=np.int32))
            self.parts = [self._keys] if len(self._keys) else []
        return self._keys

    def points(self):
        return self.keys().astype(np.float32) * (self.res or 0.05)


def estimate_floor(kz):
    """Floor voxel layer (index) = the most populated z layer in the lower
    half of the map. The L1 sees the floor around him, so the floor is a
    dense layer; ceilings and tabletops are above the median."""
    zmin = int(kz.min())
    counts = np.bincount(kz - zmin)
    upto = max(1, int(np.median(kz)) - zmin + 1)
    return zmin + int(np.argmax(counts[:upto]))


def floor_from_body(keys, res, body_z, body_xy=None):
    """Floor TOP layer index: the highest dense layer between STAND_BODY_Z_M below the
    body, counted within FLOOR_NEAR_M of body_xy if given. None if there's no dense
    layer there (sitting, lifted, stairs)."""
    lo = int(math.floor((body_z - STAND_BODY_Z_M[1]) / res))
    hi = int(math.ceil((body_z - STAND_BODY_Z_M[0]) / res))
    kz = keys[:, 2]
    m = (kz >= lo) & (kz <= hi)
    if body_xy is not None:
        near = np.hypot(keys[:, 0] * res - body_xy[0], keys[:, 1] * res - body_xy[1]) <= FLOOR_NEAR_M
        if (m & near).sum() >= 20:
            m &= near
    sel = kz[m]
    if len(sel) < 20:
        return None
    counts = np.bincount(sel - lo, minlength=hi - lo + 1)
    dense = np.flatnonzero(counts >= FLOOR_DENSE_FRAC * counts.max())
    return lo + int(dense.max())


def occupancy_grid(keys, res, band=OBSTACLE_BAND_M, body_z=None, body_xy=None):
    """Project voxels to a 2D grid at the voxel resolution.

    Returns (img, meta): img is HxW uint8 with OCCUPIED / FREE / UNKNOWN,
    row 0 = the largest y (north up, like a printed map). meta has the
    world position of the lower-left corner of the lower-left pixel
    (origin_xy, odom frame), the floor height and the band used. None if
    there's nothing to project yet."""
    if keys is None or len(keys) < 50:
        return None, None
    kx, ky, kz = keys[:, 0], keys[:, 1], keys[:, 2]
    floor = floor_from_body(keys, res, body_z, body_xy) if body_z is not None else None
    if floor is not None:                            # floor TOP from his body height (preferred)
        lo = floor + max(1, int(math.ceil(FLOOR_TOP_CLEAR_M / res - 1e-9)))
        floor_src = "body"
    else:                                            # no pose: old densest-layer estimate
        floor = estimate_floor(kz)
        lo = floor + max(1, int(math.ceil(band[0] / res)))
        floor_src = "densest layer"
    hi = floor + int(math.floor(band[1] / res))
    xmin, xmax, ymin, ymax = int(kx.min()), int(kx.max()), int(ky.min()), int(ky.max())
    w, h = xmax - xmin + 1, ymax - ymin + 1
    col = kx - xmin
    row = ymax - ky
    img = np.full((h, w), UNKNOWN, dtype=np.uint8)
    is_floor = (kz <= floor + (0 if floor_src == "body" else FLOOR_TOL_VOX)) & (kz >= floor - 3 * FLOOR_TOL_VOX - 3)
    img[row[is_floor], col[is_floor]] = FREE
    is_obst = (kz >= lo) & (kz <= hi)
    if floor_src == "body":                          # reject lone near-floor noise voxels
        sure = is_obst & (kz >= floor + int(math.ceil(OBST_SURE_M / res - 1e-9)))
        low = np.zeros((h, w), dtype=np.int32)
        np.add.at(low, (row[is_obst & ~sure], col[is_obst & ~sure]), 1)
        pad = np.pad(low, 1)
        patch = sum(pad[1 + dr:1 + dr + h, 1 + dc:1 + dc + w] for dr in (-1, 0, 1) for dc in (-1, 0, 1))
        keep = np.zeros((h, w), dtype=bool)
        keep[row[sure], col[sure]] = True
        keep |= (low > 0) & (patch >= OBST_LOW_MIN)
        img[keep] = OCCUPIED
    else:
        img[row[is_obst], col[is_obst]] = OCCUPIED  # obstacles win over floor
    meta = {
        "resolution": res,
        "width": w, "height": h,
        "origin_xy": [(xmin - 0.5) * res, (ymin - 0.5) * res],
        "floor_z": round(floor * res, 3),
        "floor_from": floor_src,
        "obstacle_band_m": list(band),
        "cells": {"occupied": int((img == OCCUPIED).sum()), "free": int((img == FREE).sum()),
                  "unknown": int((img == UNKNOWN).sum())},
    }
    return img, meta


def world_to_pixel(meta, x, y):
    """Odom-frame (x, y) -> (col, row) in the grid image (pixel centres at +0.5)."""
    res = meta["resolution"]
    col = (x - meta["origin_xy"][0]) / res
    row = meta["height"] - (y - meta["origin_xy"][1]) / res
    return col, row


class DriftTracker:
    """Start/end pose, path length and displacement for the tape-mark test.

    Put him on a taped mark, record the run, finish on the same mark facing
    the same way: displacement IS the odometry's closure error, and
    displacement / path is the drift rate."""

    def __init__(self):
        self.start = None         # (t, x, y, yaw_rad)
        self.last = None
        self.anchor = None        # (x, y) last point counted in the path
        self.path_m = 0.0
        self.samples = 0
        self.max_gap_s = 0.0

    def update(self, t, x, y, yaw):
        if self.start is None:
            self.start = (t, x, y, yaw)
            self.anchor = (x, y)
        elif self.last is not None:
            self.max_gap_s = max(self.max_gap_s, t - self.last[0])
        d = math.hypot(x - self.anchor[0], y - self.anchor[1])
        if d >= PATH_STEP_M:
            self.path_m += d
            self.anchor = (x, y)
        self.last = (t, x, y, yaw)
        self.samples += 1

    def summary(self):
        if self.start is None or self.last is None:
            return None
        t0, x0, y0, a0 = self.start
        t1, x1, y1, a1 = self.last
        disp = math.hypot(x1 - x0, y1 - y0)
        return {
            "duration_s": round(t1 - t0, 1),
            "samples": self.samples,
            "max_gap_s": round(self.max_gap_s, 2),
            "start": {"x": round(x0, 3), "y": round(y0, 3), "yaw_deg": round(math.degrees(a0), 1)},
            "end": {"x": round(x1, 3), "y": round(y1, 3), "yaw_deg": round(math.degrees(a1), 1)},
            "path_m": round(self.path_m, 3),
            "displacement_m": round(disp, 3),
            "displacement_pct_of_path": round(100 * disp / self.path_m, 2) if self.path_m > 0 else None,
            "heading_change_deg": round(wrap_deg(math.degrees(a1 - a0)), 1),
            "dx_m": round(x1 - x0, 3), "dy_m": round(y1 - y0, 3),
        }

    def banner(self):
        s = self.summary()
        if s is None:
            return "DRIFT  no pose samples - odometry never arrived"
        bar = "=" * 72
        pct = s["displacement_pct_of_path"]
        return "\n".join([
            bar,
            f"DRIFT READOUT  ({s['duration_s']:.0f} s, {s['samples']} pose samples, "
            f"longest gap {s['max_gap_s']:.1f} s)",
            f"  start pose   x {s['start']['x']:+.3f}  y {s['start']['y']:+.3f}  yaw {s['start']['yaw_deg']:+.1f} deg",
            f"  final pose   x {s['end']['x']:+.3f}  y {s['end']['y']:+.3f}  yaw {s['end']['yaw_deg']:+.1f} deg",
            f"  path length              {s['path_m']:.2f} m",
            f"  start -> end (straight)  {s['displacement_m']:.3f} m   (dx {s['dx_m']:+.3f}, dy {s['dy_m']:+.3f})"
            + (f"   = {pct:.2f}% of path" if pct is not None else ""),
            f"  heading change           {s['heading_change_deg']:+.1f} deg",
            "  Tape-mark test: if he ended on the start mark facing the start way, the",
            "  straight-line and heading numbers above ARE the odometry drift.",
            bar,
        ])


def height_rgb(z, z_range=None):
    if len(z) == 0:
        return np.empty((0, 3), dtype=np.uint8)
    lo, hi = z_range or (np.percentile(z, 2), np.percentile(z, 98))
    t = np.clip((z - lo) / max(hi - lo, 1e-3), 0, 1)
    r = np.clip(2 * t - 0.6, 0, 1)
    g = np.clip(1.6 * t, 0, 1) * 0.9 + 0.1
    b = np.clip(1 - 1.8 * t, 0, 1)
    return (np.stack([r, g, b], axis=1) * 255).astype(np.uint8)


def write_ply(path, points, colors):
    """Binary little-endian PLY: float32 x y z, uchar red green blue."""
    n = len(points)
    header = ("ply\nformat binary_little_endian 1.0\n"
              f"comment robodog accumulated voxel map, odom frame, metres\n"
              f"element vertex {n}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\n"
              "end_header\n").encode()
    rec = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                             ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = points[:, 0], points[:, 1], points[:, 2]
    rec["r"], rec["g"], rec["b"] = colors[:, 0], colors[:, 1], colors[:, 2]
    with open(path, "wb") as f:
        f.write(header)
        f.write(rec.tobytes())


def export_map(folder, vmap, drift=None, source=None, extra=None):
    """Write cloud.ply, grid.png and map.json into folder. Returns a one-line
    summary, or a reason it wrote nothing."""
    from PIL import Image

    if vmap is None or len(vmap) == 0:
        return "MAP    nothing to export (no lidar voxels arrived)"
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pts = vmap.points()
    write_ply(folder / "cloud.ply", pts, height_rgb(pts[:, 2]))
    img, gmeta = occupancy_grid(vmap.keys(), vmap.res, body_z=vmap.body_z, body_xy=vmap.body_xy)
    if img is not None:
        Image.fromarray(img, mode="L").save(folder / "grid.png")
    meta = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "source": source,
        "frame": "odom (rt/utlidar/robot_pose frame; origin = where the dog was at power-on)",
        "cloud": {"file": "cloud.ply", "points": int(len(pts)), "voxel_resolution_m": vmap.res,
                  "lidar_messages": vmap.messages, "map_full": vmap.full,
                  "note": "voxel centres; voxel index = round(point / voxel_resolution)"},
        "grid": None if img is None else {
            "file": "grid.png", **gmeta,
            "origin": [gmeta["origin_xy"][0], gmeta["origin_xy"][1], 0.0],
            "pixel_values": {"occupied": OCCUPIED, "free": FREE, "unknown": UNKNOWN},
            "note": "row 0 = max y (north up); origin = odom (x, y) of the lower-left "
                    "corner of the lower-left pixel, as in ROS map_server",
        },
        "drift": drift.summary() if drift else None,
        **(extra or {}),
    }
    (folder / "map.json").write_text(json.dumps(meta, indent=2))
    g = "" if img is None else f", grid {gmeta['width']}x{gmeta['height']} @ {vmap.res} m"
    return f"MAP    {len(pts)} voxels{g} -> {folder}/ (cloud.ply, grid.png, map.json)"
