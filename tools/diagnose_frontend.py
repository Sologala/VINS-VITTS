"""Diagnose the frontend feature quality against ground-truth poses.

For each feature observed from >= 4 frames: DLT triangulate with GT camera
poses, then measure per-observation reprojection error (px). KLT mismatches
show up as large residuals / triangulation failures.
"""
import sys
import numpy as np
from collections import defaultdict

from viltts.sim.dataset import Dataset
from viltts.sim.sensors import camera_pose_from_imu
from viltts.est.updater_static import triangulate
from viltts.est.state import State
from viltts.lie import quat_2_Rot, skew

DS = sys.argv[1] if len(sys.argv) > 1 else "data/viltts_Fseg.npz"
ds = Dataset.load(DS)
K = ds.K
extL = (ds.ext_left_q, ds.ext_left_p)
extR = (ds.ext_right_q, ds.ext_right_p)

# group observations by feature
groups = defaultdict(list)
for f, c, i, uv in zip(ds.obs_static_frame, ds.obs_static_cam,
                       ds.obs_static_feat, ds.obs_static_uv):
    groups[int(i)].append((int(f), int(c), uv))
for f, c, i, uv in zip(ds.obs_target_frame, ds.obs_target_cam,
                       ds.obs_target_feat, ds.obs_target_uv):
    groups[-(int(i) + 1)].append((int(f), int(c), uv))  # negative ids = target

# GT camera poses per frame
def cam_pose(f, c):
    q_IG = ds.frame_q_IG[f].astype(float)
    p_I = ds.frame_p_I[f].astype(float)
    return camera_pose_from_imu(q_IG, p_I, extL if c == 0 else extR)

# triangulate with DLT using GT poses (static features)
def triang_gt(obs):
    A, b = [], []
    for f, c, uv in obs:
        q_CG, p_CG = cam_pose(f, c)
        R_CG = quat_2_Rot(q_CG)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        br = np.array([(uv[0] - cx) / fx, (uv[1] - cy) / fy, 1.0])
        bx = skew(br)
        A.append(bx @ R_CG)
        b.append(bx @ R_CG @ p_CG)
    X, *_ = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)
    return X


def triang_gt_target(obs):
    """Triangulate a target feature in the target body frame (rigid body)."""
    A, b = [], []
    for f, c, uv in obs:
        q_CG, p_CG = cam_pose(f, c)
        R_CG = quat_2_Rot(q_CG)
        R_GT = quat_2_Rot(ds.frame_q_TG[f].astype(float)).T
        p_T = ds.frame_p_T[f].astype(float)  # rep-point-anchored GT
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        br = np.array([(uv[0] - cx) / fx, (uv[1] - cy) / fy, 1.0])
        bx = skew(br)
        A.append(bx @ R_CG @ R_GT)
        b.append(bx @ R_CG @ (p_CG - p_T))
    pf, *_ = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)
    return pf

def reproj_err(X, f, c, uv):
    q_CG, p_CG = cam_pose(f, c)
    R = quat_2_Rot(q_CG)
    xc = R @ (X - p_CG)
    if xc[2] <= 0:
        return np.inf
    u = K[0, 0] * xc[0] / xc[2] + K[0, 2]
    v = K[1, 1] * xc[1] / xc[2] + K[1, 2]
    return np.hypot(u - uv[0], v - uv[1])

# analyze tracks with >= 4 obs
rows = []
for fid, obs in groups.items():
    if len(obs) < 4:
        continue
    if fid < 0:
        # target feature: triangulate in the target body frame
        pf = triang_gt_target(obs)
        errs = []
        for f, c, uv in obs:
            R_GT = quat_2_Rot(ds.frame_q_TG[f].astype(float)).T
            X = ds.frame_p_T[f].astype(float) + R_GT @ pf
            errs.append(reproj_err(X, f, c, uv))
        errs = np.array([e for e in errs if np.isfinite(e)])
        if len(errs) == 0:
            continue
        dist = np.linalg.norm(ds.frame_p_T[obs[0][0]] - ds.frame_p_I[obs[0][0]])
        rows.append((fid, len(obs), np.median(errs), np.mean(errs), errs.max(), dist))
        continue
    X = triang_gt(obs)
    errs = [reproj_err(X, f, c, uv) for f, c, uv in obs]
    errs = np.array([e for e in errs if np.isfinite(e)])
    if len(errs) == 0:
        continue
    dist = np.linalg.norm(X - ds.frame_p_I[obs[0][0]])
    rows.append((fid, len(obs), np.median(errs), np.mean(errs), errs.max(), dist))

rows = np.array(rows, dtype=float)
print(f"features with >=4 obs: {len(rows)}")
for name, idx in [("static", rows[:, 0] >= 0), ("target", rows[:, 0] < 0)]:
    r = rows[idx]
    if len(r):
        print(f"{name}: n={len(r)} track_len mean={r[:,1].mean():.1f} "
              f"median_err median={np.median(r[:,2]):.2f} mean={r[:,3].mean():.2f} "
              f"p90={np.percentile(r[:,4],90):.2f} max={r[:,4].max():.1f}px "
              f"dist mean={r[:,5].mean():.1f}m")
        bad = r[:, 4] > 5
        print(f"   tracks with max err > 5px: {bad.sum()} ({bad.mean()*100:.1f}%)")
