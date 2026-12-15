"""Analyze the frontend observation error FIELD (per-frame flow residuals).

For each tracked static feature with a GT-triangulated 3D position:
    e(f) = observed_uv(f) - project(X_gt, GT_pose(f))
Statistics of e reveal systematic biases (focal mismatch -> radial pattern,
principal point -> uniform shift, KLT drift -> error growing along the track).
"""
import sys
import numpy as np
from collections import defaultdict

from viltts.sim.dataset import Dataset
from viltts.sim.sensors import camera_pose_from_imu
from viltts.est.updater_static import triangulate
from viltts.lie import quat_2_Rot, skew

DS = sys.argv[1] if len(sys.argv) > 1 else "data/viltts_Fseg.npz"
ds = Dataset.load(DS)
K = ds.K
extL = (ds.ext_left_q, ds.ext_left_p)
extR = (ds.ext_right_q, ds.ext_right_p)

groups = defaultdict(list)
for f, c, i, uv in zip(ds.obs_static_frame, ds.obs_static_cam,
                       ds.obs_static_feat, ds.obs_static_uv):
    groups[int(i)].append((int(f), int(c), uv))


class _Clones:
    def __init__(self, ds):
        self.clones = [(float(ds.frame_t[f]), ds.frame_q_IG[f].astype(float),
                        ds.frame_p_I[f].astype(float)) for f in range(len(ds.frame_t))]


st = _Clones(ds)


def project(X, f, c):
    q_CG, p_CG = camera_pose_from_imu(ds.frame_q_IG[f].astype(float),
                                      ds.frame_p_I[f].astype(float), extL if c == 0 else extR)
    R = quat_2_Rot(q_CG)
    xc = R @ (X - p_CG)
    if xc[2] <= 0:
        return None
    return np.array([K[0, 0] * xc[0] / xc[2] + K[0, 2], K[1, 1] * xc[1] / xc[2] + K[1, 2]])


n_feats = 0
err_by_frame = defaultdict(list)   # frame -> list of error vectors
err_by_age = defaultdict(list)     # track age -> error norms
err_by_pos = []                    # (u, v, |e|) for spatial pattern

for fid, obs in groups.items():
    if len(obs) < 6:
        continue
    X = triangulate(st, obs, K, extL, extR)
    n_feats += 1
    obs_sorted = sorted(obs, key=lambda o: o[0])
    first_frame = obs_sorted[0][0]
    for f, c, uv in obs_sorted:
        pred = project(X, f, c)
        if pred is None:
            continue
        e = np.asarray(uv, float) - pred
        err_by_frame[f].append(e)
        err_by_age[f - first_frame].append(np.linalg.norm(e))
        err_by_pos.append((uv[0], uv[1], np.linalg.norm(e)))

print(f"features: {n_feats}")
frames = sorted(err_by_frame)
for f in [0, 5, 20, 50, 100, 200, 300, 400, 500, 599]:
    if f in err_by_frame:
        e = np.array(err_by_frame[f])
        print(f"frame {f:3d}: n={len(e):5d} mean_err=({e[:,0].mean():+.2f},{e[:,1].mean():+.2f}) "
              f"rms={np.sqrt((e**2).mean()):.2f}px")
ages = sorted(err_by_age)
print("err vs track age (mean |e| px):")
for a in ages[:20]:
    e = np.array(err_by_age[a])
    print(f"  age {a:3d}: n={len(e):5d} mean={e.mean():.2f} p90={np.percentile(e,90):.2f}")
# radial error pattern (focal mismatch shows as radial component growing with radius)
pos = np.array(err_by_pos)
rad = np.array([(u - 320.0, v - 240.0) for u, v, _ in err_by_pos])
r = np.linalg.norm(rad, axis=1)
e_all = np.array([np.array(err_by_frame[f]) for f in err_by_frame], dtype=object)
# rebuild full error vectors: rerun is expensive; instead use per-frame means vs frame
print("radial analysis (all obs):")
print("  radius bins: mean radial component of error")
for r0, r1 in [(0, 80), (80, 160), (160, 240), (240, 320), (320, 500)]:
    m = (r >= r0) & (r < r1)
    if m.any():
        print(f"  r in [{r0:3d},{r1:3d}): n={m.sum():5d} mean|e|={pos[m,2].mean():.2f}px")
print("spatial pattern (mean err by image region):")
pos = np.array(err_by_pos)
for u0, u1, v0, v1, label in [(0, 320, 0, 240, "TL"), (320, 640, 0, 240, "TR"),
                              (0, 320, 240, 480, "BL"), (320, 640, 240, 480, "BR")]:
    m = (pos[:, 0] >= u0) & (pos[:, 0] < u1) & (pos[:, 1] >= v0) & (pos[:, 1] < v1)
    if m.any():
        print(f"  {label}: n={m.sum():5d} mean_err={pos[m,2].mean():.2f}px")
