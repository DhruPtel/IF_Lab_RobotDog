"""Loop closure + pose-graph optimisation for slam.py. Runs in .venv-slam
(kiss-slam / map_closures pin numpy<2.3 and pydantic<2.14, which would
downgrade the main venv). Not meant to be run by hand:

  .venv-slam/bin/python slam_backend.py <localmaps.npz> <params.json> <result.json>

localmaps.npz: keyposes (n,4,4) from the dog's odometry, and points_<k>
(Nk,3) = local map k in ITS keypose frame.

Graph as in kiss_slam.KissSLAM, minus its KISS-ICP odometry: the dog's own
lidar-inertial odometry links consecutive keyposes (re-running ICP on its
already-fused windows adds nothing; docs/MAPPING_DECISION.md).
Loop-closure candidates for local map k, against maps at least min_id_gap
older:
  - proximity: maps whose odometry keypose is within prox_radius_m (indoors
    the odometry is good enough that a revisit lands close to where it was)
  - MapClosures (KISS-SLAM's place recognition): best match on 2D density
    images. Needs a fine density_map_resolution (0.02 m) at room scale -
    at the 0.1-0.5 m defaults the images are ~30-100 px and ORB finds
    nothing - and voxels are filled in (jitter) so the image isn't a dot grid.
Each candidate is verified: coarse-to-fine point-to-plane ICP from the
candidate's initial guess, then voxel overlap >= overlap_threshold (as
kiss_slam LoopCloser), then a plausibility gate: the correction vs odometry
must be under max_fix_m + max_fix_frac x path between them, and max_fix_deg.
"""
import json
import sys
import time

import numpy as np
import open3d as o3d
from map_closures.config.config import MapClosuresConfig
from map_closures.map_closures import MapClosures

from kiss_slam.config.config import PoseGraphOptimizerConfig
from kiss_slam.pose_graph_optimizer import PoseGraphOptimizer
from kiss_slam.voxel_map import VoxelMap


def pcd_of(points, voxel):
    """Tensor point cloud with normals. (kiss_slam's VoxelMap normals need several
    points per voxel; ours are already one per 5 cm voxel, so estimate them here.)"""
    pcd = o3d.t.geometry.PointCloud(o3d.core.Tensor(np.asarray(points, dtype=np.float32)))
    pcd = pcd.voxel_down_sample(voxel)
    pcd.estimate_normals(max_nn=20, radius=voxel * 3)
    return pcd


def icp(source, target, guess, thresholds):
    algo = o3d.t.pipelines.registration.TransformationEstimationPointToPlane()
    crit = o3d.t.pipelines.registration.ICPConvergenceCriteria(relative_rmse=1e-5, max_iteration=60)
    T = o3d.core.Tensor(guess)
    for th in thresholds:
        r = o3d.t.pipelines.registration.icp(source, target, th, T, algo, crit)
        T = r.transformation
    return T.numpy(), float(r.fitness)


def overlap(source, target, T, voxel):
    u = VoxelMap(voxel)
    u.add_points((source.point.positions.numpy().astype(np.float64)) @ T[:3, :3].T + T[:3, 3])
    ns = u.num_voxels()
    nt = len(target.point.positions)
    u.add_points(target.point.positions.numpy().astype(np.float64))
    return (ns + nt - u.num_voxels()) / max(min(ns, nt), 1)


def jitter(points, cell, copies, rng):
    off = rng.uniform(-cell / 2, cell / 2, size=(copies, len(points), 3))
    off[..., 2] = 0
    return np.concatenate([points] + [points + o for o in off])


def main(npz_path, params_path, out_path):
    p = json.loads(open(params_path).read())
    data = np.load(npz_path)
    K = data["keyposes"]
    n = len(K)
    rng = np.random.default_rng(0)
    mc = MapClosures(MapClosuresConfig(density_map_resolution=p["density_map_resolution"],
                                       density_threshold=p["density_threshold"],
                                       hamming_distance_threshold=p["hamming_distance_threshold"],
                                       inliers_threshold=p["inliers_threshold"]))
    pgo = PoseGraphOptimizer(PoseGraphOptimizerConfig(max_iterations=p["pgo_iterations"]))
    info_odom = np.eye(6) * p["odom_weight"]
    info_loop = np.eye(6) * p["loop_weight"]
    path = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(K[:, :2, 3], axis=0), axis=1))])
    pcds, closures, rejected = [], [], []
    t0 = time.time()
    for k in range(n):
        pts = data[f"points_{k}"]
        pcds.append(pcd_of(pts, p["voxel_size"]))
        pgo.add_variable(k, K[k])
        if k == 0:
            pgo.fix_variable(0)
        else:
            pgo.add_factor(k, k - 1, np.linalg.inv(K[k - 1]) @ K[k], info_odom)
        # candidates: {ref: (source, initial guess of X_k^-1 X_ref)}
        cands = {}
        older = [j for j in range(k - p["min_id_gap"] + 1)]
        if older:
            d = np.linalg.norm(K[older, :2, 3] - K[k, :2, 3], axis=1)
            for i in np.argsort(d)[:p["prox_max_candidates"]]:
                if d[i] <= p["prox_radius_m"]:
                    cands[older[i]] = ("proximity", np.linalg.inv(K[k]) @ K[older[i]])
        c = mc.get_best_closure(k, jitter(pts, p["voxel_size"], p["jitter_copies"], rng))
        if c.number_of_inliers >= p["inliers_threshold"] and c.source_id >= 0 and \
                k - c.source_id >= p["min_id_gap"] and c.source_id not in cands:
            cands[int(c.source_id)] = ("mapclosures", np.asarray(c.pose))
        for ref, (src, guess) in cands.items():
            T, fit = icp(pcds[ref], pcds[k], guess, p["icp_thresholds"])
            ov = overlap(pcds[ref], pcds[k], T, p["overlap_voxel"])
            dT = np.linalg.inv(np.linalg.inv(K[k]) @ K[ref]) @ T     # disagreement with odometry
            dm = float(np.linalg.norm(dT[:2, 3]))
            dd = float(np.degrees(abs(np.arctan2(dT[1, 0], dT[0, 0]))))
            limit = p["max_fix_m"] + p["max_fix_frac"] * (path[k] - path[ref])
            row = {"ref": int(ref), "query": int(k), "source": src, "overlap": round(ov, 3),
                   "fitness": round(fit, 3), "disagree_m": round(dm, 3), "disagree_deg": round(dd, 2)}
            if ov < p["overlap_threshold"]:
                rejected.append({**row, "why": "low overlap"})
            elif dm > limit or dd > p["max_fix_deg"]:
                rejected.append({**row, "why": f"implausible fix (limit {limit:.2f} m, {p['max_fix_deg']} deg)"})
            else:
                pgo.add_factor(ref, k, T, info_loop)
                closures.append(row)
    if closures:
        pgo.optimize()
    est = pgo.estimates()
    out = {"keyposes": [np.asarray(est[k]).tolist() for k in range(n)], "closures": closures,
           "rejected": rejected, "seconds": round(time.time() - t0, 2)}
    open(out_path, "w").write(json.dumps(out))


if __name__ == "__main__":
    main(*sys.argv[1:4])
