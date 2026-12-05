#!/usr/bin/env python3
"""Offline SLAM on a recording: loop closure on top of the dog's own odometry.

  ./run.sh slam runs/<ts>-record.sensors          (or runs/<ts>-record.jsonl, or -agent.*)
  ./run.sh slam runs/<ts>-record.sensors --split 1.0

Reads the .sensors/ sidecar that record.py and agent.py --viz/--map write
(poses.jsonl + lidar/*.npz voxel windows in the odom frame), and writes
runs/<ts>-<script>.slam/:
  poses.jsonl     the trajectory after loop closure, same format as .sensors/poses.jsonl
  cloud.ply, grid.png, map.json   the map rebuilt with the corrected poses
  compare.png     odometry map | SLAM map, trajectories drawn on top
  slam.json       closures, per-local-map correction, drift numbers
and prints a SLAM READOUT.

How: the trajectory is cut into local maps every SPLIT_M of travel. Local
map k = the lidar windows of that stretch, in the frame of its first pose
(keypose K_k). slam_backend.py (run in .venv-slam) links consecutive
keyposes with the dog's odometry, finds revisited places with MapClosures,
checks each with ICP + overlap, and optimises the pose graph. Each window
is then moved by its local map's correction C_k = K'_k K_k^-1.

What the readout means: "correction at the end" is how far SLAM moved the
final pose, i.e. its estimate of the odometry drift accumulated over the run.
No closures = nothing was corrected (too short, never came back, or the
place recognition didn't match).

One-time setup:  python3 -m venv .venv-slam && .venv-slam/bin/pip install kiss-slam
"""
import argparse
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from mapping import VoxelMap, export_map, occupancy_grid, world_to_pixel

# ─── Configuration ───────────────────────────────────────────────────
SPLIT_M = 1.0              # new local map every this much travel
SPLIT_MAX_WINDOWS = 40     # ... or this many lidar windows (standing / turning in place)
MAX_POSE_GAP_S = 0.5       # skip a lidar window with no pose within this
WINDOW_RANGE_M = 3.5       # keep window points within this of the dog (the window is 6.4 m)
BACKEND = dict(               # see slam_backend.py for what each stage does
    voxel_size=0.05,             # local-map voxels (the dog's own resolution)
    min_id_gap=3,                # only close against maps this many local maps older
    prox_radius_m=1.5,           # proximity candidates: older keyposes this close by odometry
    prox_max_candidates=2,
    density_map_resolution=0.02, # MapClosures image cell. Its 0.5 default is outdoor scale: at
                                 # 0.1 m a room is ~30x50 px and ORB finds no features at all
    density_threshold=0.05,
    hamming_distance_threshold=50,
    inliers_threshold=5,
    jitter_copies=3,             # fill each 5 cm voxel so the density image isn't a dot grid
    icp_thresholds=[0.5, 0.2, 0.08],   # coarse-to-fine correspondence distances, m
    overlap_voxel=0.05,
    overlap_threshold=0.4,       # ICP-aligned voxel overlap needed (as kiss_slam LoopCloser)
    max_fix_m=0.15, max_fix_frac=0.05, max_fix_deg=10.0,   # plausibility: drift can't exceed this
    odom_weight=1.0, loop_weight=1.0,
    pgo_iterations=20,
)
SLAM_PY = Path(__file__).with_name(".venv-slam") / "bin" / "python"
# ─────────────────────────────────────────────────────────────────────


# ── poses ───────────────────────────────────────────────────────────
def quat_to_R(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def R_to_quat(R):
    w = math.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = math.copysign(math.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2, R[2, 1] - R[1, 2])
    y = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2, R[0, 2] - R[2, 0])
    z = math.copysign(math.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2, R[1, 0] - R[0, 1])
    return [x, y, z, w]


def yaw_of(T):
    return math.atan2(T[1, 0], T[0, 0])


def load_poses(folder):
    rows = [json.loads(line) for line in (folder / "poses.jsonl").open() if line.strip()]
    if any(r.get("src") == "robot_pose" for r in rows):
        rows = [r for r in rows if r.get("src") == "robot_pose"]   # the lidar's own frame
    rows.sort(key=lambda r: r["t"])
    t = np.array([r["t"] for r in rows])
    p = np.array([r["p"] for r in rows], dtype=float)
    q = np.array([r["q"] for r in rows], dtype=float)
    return t, p, q


def pose_at(t, ts, ps, qs):
    """4x4 odom pose at time t (linear position, normalised-lerp rotation), or None."""
    i = int(np.searchsorted(ts, t))
    if i == 0 or i >= len(ts):
        j = 0 if i == 0 else len(ts) - 1
        if abs(ts[j] - t) > MAX_POSE_GAP_S:
            return None
        a, pa, qa = 0.0, ps[j], qs[j]
        pb, qb = pa, qa
    else:
        if min(t - ts[i - 1], ts[i] - t) > MAX_POSE_GAP_S:
            return None
        a = (t - ts[i - 1]) / max(ts[i] - ts[i - 1], 1e-9)
        pa, pb, qa, qb = ps[i - 1], ps[i], qs[i - 1], qs[i]
    if np.dot(qa, qb) < 0:
        qb = -qb
    q = (1 - a) * qa + a * qb
    T = np.eye(4)
    T[:3, :3] = quat_to_R(q / np.linalg.norm(q))
    T[:3, 3] = (1 - a) * pa + a * pb
    return T


def to_frame(T, pts):
    """odom points -> the frame of pose T."""
    return (pts - T[:3, 3]) @ T[:3, :3]


def apply(T, pts):
    return pts @ T[:3, :3].T + T[:3, 3]


# ── main ────────────────────────────────────────────────────────────
def resolve(arg):
    p = Path(arg)
    if p.suffix == ".jsonl":
        p = p.with_suffix(".sensors")
    if not (p / "poses.jsonl").exists() or not (p / "lidar").is_dir():
        sys.exit(f"slam: {p} is not a .sensors folder with poses.jsonl and lidar/ "
                 "(record with ./run.sh record, or agent --map/--viz)")
    return p


def run(sensors, split=SPLIT_M, backend=BACKEND, quiet=False):
    say = (lambda *a: None) if quiet else print
    ts, ps, qs = load_poses(sensors)
    files = sorted((sensors / "lidar").glob("*.npz"), key=lambda f: int(f.stem))
    windows = []                                     # (t, odom pose, odom points)
    for f in files:
        t = int(f.stem) / 1000
        T = pose_at(t, ts, ps, qs)
        if T is None:
            continue
        d = np.load(f)
        pts = d["k"].astype(np.float64) * float(d["res"])
        near = np.hypot(pts[:, 0] - T[0, 3], pts[:, 1] - T[1, 3]) <= WINDOW_RANGE_M
        windows.append((t, T, pts[near]))
    say(f"SLAM   {sensors}: {len(ts)} poses, {len(files)} lidar windows ({len(windows)} with a pose)")
    if len(windows) < 2:
        sys.exit("slam: fewer than 2 usable lidar windows - nothing to do")

    # local maps
    segs, cur = [], None
    for i, (t, T, _) in enumerate(windows):
        if (cur is None or np.linalg.norm(T[:2, 3] - windows[cur[0]][1][:2, 3]) > split
                or len(cur) >= SPLIT_MAX_WINDOWS):
            cur = [i]
            segs.append(cur)
        else:
            cur.append(i)
    K = np.stack([windows[s[0]][1] for s in segs])
    tmp = Path(tempfile.mkdtemp(prefix="slam-"))
    arrays = {"keyposes": K}
    for k, s in enumerate(segs):
        pts = np.concatenate([to_frame(K[k], windows[i][2]) for i in s])
        arrays[f"points_{k}"] = np.unique(np.round(pts / backend["voxel_size"]), axis=0) * backend["voxel_size"]
    np.savez(tmp / "localmaps.npz", **arrays)
    (tmp / "params.json").write_text(json.dumps(backend))
    say(f"SLAM   {len(segs)} local maps (every {split} m) -> loop closure in .venv-slam ...")
    if not SLAM_PY.exists():
        sys.exit(f"slam: {SLAM_PY} missing. One-time setup:\n"
                 "  python3 -m venv .venv-slam && .venv-slam/bin/pip install kiss-slam")
    proc = subprocess.run([str(SLAM_PY), str(Path(__file__).with_name("slam_backend.py")),
                           str(tmp / "localmaps.npz"), str(tmp / "params.json"), str(tmp / "result.json")],
                          capture_output=True, text=True)
    if proc.returncode != 0:
        sys.exit(f"slam: backend failed:\n{proc.stderr[-2000:]}")
    res = json.loads((tmp / "result.json").read_text())
    K2 = np.array(res["keyposes"])
    C = [K2[k] @ np.linalg.inv(K[k]) for k in range(len(segs))]
    seg_of = np.empty(len(windows), dtype=int)
    for k, s in enumerate(segs):
        seg_of[s] = k
    return {"windows": windows, "segs": segs, "K": K, "K2": K2, "C": C, "seg_of": seg_of,
            "result": res, "poses": (ts, ps, qs)}


def correct_poses(out):
    """Every recorded pose moved by its local map's correction (by time)."""
    ts, ps, qs = out["poses"]
    seg_t = np.array([out["windows"][s[0]][0] for s in out["segs"]])
    rows = []
    for t, p, q in zip(ts, ps, qs):
        k = max(int(np.searchsorted(seg_t, t, side="right")) - 1, 0)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = quat_to_R(q), p
        T2 = out["C"][k] @ T
        rows.append({"t": round(float(t), 3), "p": [round(float(v), 4) for v in T2[:3, 3]],
                     "q": [round(v, 5) for v in R_to_quat(T2[:3, :3])], "src": "slam"})
    return rows


def compare_png(path, odom_map, slam_map, odom_xy, slam_xy, scale=3):
    from PIL import Image, ImageDraw
    panels = []
    for vmap, xy, title in ((odom_map, odom_xy, "odometry only"), (slam_map, slam_xy, "after loop closure")):
        img, meta = occupancy_grid(vmap.keys(), vmap.res, body_z=vmap.body_z, body_xy=vmap.body_xy)
        im = Image.fromarray(img, mode="L").convert("RGB")
        im = im.resize((im.width * scale, im.height * scale), Image.NEAREST)
        dr = ImageDraw.Draw(im)
        px = [world_to_pixel(meta, x, y) for x, y in xy]
        if len(px) > 1:
            dr.line([(c * scale, r * scale) for c, r in px], fill=(220, 40, 40), width=2)
        dr.text((5, 5), title, fill=(0, 0, 200))
        panels.append(im)
    h = max(p.height for p in panels)
    out = Image.new("RGB", (sum(p.width for p in panels) + 10, h), (255, 255, 255))
    x = 0
    for p in panels:
        out.paste(p, (x, 0))
        x += p.width + 10
    out.save(path)


def main():
    ap = argparse.ArgumentParser(description="Offline loop-closure SLAM on a .sensors recording.")
    ap.add_argument("recording", help="runs/<ts>-<script>.sensors (or the matching .jsonl)")
    ap.add_argument("--split", type=float, default=SPLIT_M, help=f"metres of travel per local map (default {SPLIT_M})")
    args = ap.parse_args()
    sensors = resolve(args.recording)
    out = run(sensors, args.split)
    res = out["result"]
    for c in res["closures"]:
        print(f"SLAM   closure {c['query']:>3} -> {c['ref']:<3} {c['source']:<11} overlap {c['overlap']:.2f}  "
              f"odometry off by {c['disagree_m']:.3f} m, {c['disagree_deg']:.1f} deg")
    for c in res["rejected"]:
        print(f"SLAM   rejected {c['query']:>3} -> {c['ref']:<3} {c['source']:<11} overlap {c['overlap']:.2f}  "
              f"off by {c['disagree_m']:.3f} m, {c['disagree_deg']:.1f} deg: {c['why']}")

    folder = sensors.with_suffix(".slam")
    folder.mkdir(exist_ok=True)
    rows = correct_poses(out)
    (folder / "poses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    odom_map, slam_map = VoxelMap(), VoxelMap()
    odom_map.body_z = slam_map.body_z = float(np.median([w[1][2, 3] for w in out["windows"]]))
    odom_map.body_xy = slam_map.body_xy = tuple(out["windows"][-1][1][:2, 3])
    res_m = float(np.load(next((sensors / "lidar").glob("*.npz")))["res"])
    for i, (_, _, pts) in enumerate(out["windows"]):
        odom_map.add(pts, res_m)
        slam_map.add(apply(out["C"][out["seg_of"][i]], pts), res_m)
    Cend = out["C"][-1]
    corr = [{"local_map": k, "t": out["windows"][s[0]][0], "shift_m": round(float(np.linalg.norm(c[:2, 3])), 3),
             "yaw_deg": round(math.degrees(yaw_of(c)), 2)} for k, (s, c) in enumerate(zip(out["segs"], out["C"]))]
    o0, o1 = out["windows"][0][1], out["windows"][-1][1]
    s1 = Cend @ o1
    summary = {
        "local_maps": len(out["segs"]), "split_m": args.split, "closures": res["closures"],
        "rejected": res["rejected"], "backend_s": res["seconds"],
        "correction_at_end": {"shift_m": round(float(np.linalg.norm(s1[:2, 3] - o1[:2, 3])), 3),
                              "yaw_deg": round(math.degrees(yaw_of(Cend)), 2)},
        "start_to_end_m": {"odometry": round(float(np.linalg.norm(o1[:2, 3] - o0[:2, 3])), 3),
                           "slam": round(float(np.linalg.norm(s1[:2, 3] - o0[:2, 3])), 3)},
        "per_local_map": corr, "params": BACKEND,
    }
    (folder / "slam.json").write_text(json.dumps(summary, indent=2))
    print(export_map(folder, slam_map, source=str(sensors), extra={"slam": {k: summary[k] for k in
                                                                            ("local_maps", "correction_at_end")}}))
    compare_png(folder / "compare.png", odom_map, slam_map,
                [w[1][:2, 3] for w in out["windows"]],
                [(out["C"][out["seg_of"][i]] @ w[1])[:2, 3] for i, w in enumerate(out["windows"])])
    ce = summary["correction_at_end"]
    se = summary["start_to_end_m"]
    print(f"\nSLAM READOUT  {len(out['segs'])} local maps, {len(res['closures'])} loop closure(s) "
          f"({len(res['rejected'])} candidate(s) rejected), backend {res['seconds']} s")
    if not res["closures"]:
        print("  no closures: nothing corrected (run too short, never came back to a place, or no match)")
    print(f"  correction at the end   {ce['shift_m']:.3f} m, {ce['yaw_deg']:+.2f} deg   "
          "(= estimated odometry drift over the run)")
    print(f"  start -> end            odometry {se['odometry']:.3f} m, after SLAM {se['slam']:.3f} m   "
          "(ended on the start mark? the smaller, the better)")
    print(f"  -> {folder}/  (poses.jsonl, cloud.ply, grid.png, compare.png, slam.json)")


if __name__ == "__main__":
    main()
