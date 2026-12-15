"""Run VINS on the F-seg static stream after ground-truth-based cleaning.

Keeps only observations whose reprojection error (against GT-pose triangulation)
is < 3 px. If VINS recovers, the remaining bad observations are the problem;
if not, something else is systematically wrong.
"""
import numpy as np
from collections import defaultdict

from viltts.config import Config
from viltts.sim.dataset import Dataset
from viltts.est.vio import VILTT
from viltts.sim.sensors import camera_pose_from_imu
from viltts.lie import quat_2_Rot
from run_est import compute_metrics
from viltts.est.updater_static import triangulate

ds = Dataset.load("data/viltts_Fseg.npz")
K = ds.K
extL = (ds.ext_left_q, ds.ext_left_p)
extR = (ds.ext_right_q, ds.ext_right_p)


def cam_pose(f, c):
    return camera_pose_from_imu(ds.frame_q_IG[f].astype(float),
                                ds.frame_p_I[f].astype(float), extL if c == 0 else extR)


groups = defaultdict(list)
for f, c, i, uv in zip(ds.obs_static_frame, ds.obs_static_cam,
                       ds.obs_static_feat, ds.obs_static_uv):
    groups[int(i)].append((int(f), int(c), uv))

# lightweight clone store (no covariance) — only clones are used by triangulate
class _Clones:
    def __init__(self, ds):
        self.clones = [(float(ds.frame_t[f]), ds.frame_q_IG[f].astype(float), ds.frame_p_I[f].astype(float))
                       for f in range(len(ds.frame_t))]

st = _Clones(ds)


def reproj(X, f, c, uv):
    q_CG, p_CG = cam_pose(f, c)
    R = quat_2_Rot(q_CG)
    xc = R @ (X - p_CG)
    if xc[2] <= 0:
        return 1e9
    u = K[0, 0] * xc[0] / xc[2] + K[0, 2]
    v = K[1, 1] * xc[1] / xc[2] + K[1, 2]
    return np.hypot(u - uv[0], v - uv[1])


keep_f, keep_c, keep_i, keep_uv = [], [], [], []
for fid, obs in groups.items():
    if len(obs) < 4:
        continue
    X = triangulate(st, obs, K, extL, extR)
    errs = [reproj(X, f, c, uv) for f, c, uv in obs]
    idx = list(range(len(obs)))
    while True:
        e = [errs[j] for j in idx]
        if max(e) < 3.0 or len(idx) <= 4:
            break
        idx.pop(int(np.argmax(e)))
    for j in idx:
        f, c, uv = obs[j]
        keep_f.append(f); keep_c.append(c); keep_i.append(fid); keep_uv.append(uv)

ds2 = Dataset(
    meta=dict(ds.meta),
    imu_t=ds.imu_t, imu_gyro=ds.imu_gyro, imu_acc=ds.imu_acc,
    imu_bias_gyro=ds.imu_bias_gyro, imu_bias_acc=ds.imu_bias_acc,
    imu_q=ds.imu_q, imu_p=ds.imu_p, imu_v=ds.imu_v,
    K=ds.K, ext_left_q=ds.ext_left_q, ext_left_p=ds.ext_left_p,
    ext_right_q=ds.ext_right_q, ext_right_p=ds.ext_right_p,
    frame_t=ds.frame_t, frame_q_IG=ds.frame_q_IG, frame_p_I=ds.frame_p_I,
    frame_v_I=ds.frame_v_I, frame_q_TG=ds.frame_q_TG, frame_p_T=ds.frame_p_T,
    frame_v_T=ds.frame_v_T, frame_w_T=ds.frame_w_T, frame_tgt_center=ds.frame_tgt_center,
    obs_static_frame=np.array(keep_f, np.int32), obs_static_cam=np.array(keep_c, np.int8),
    obs_static_feat=np.array(keep_i, np.int32), obs_static_uv=np.array(keep_uv, np.float32),
    obs_target_frame=ds.obs_target_frame[:0].copy(), obs_target_cam=ds.obs_target_cam[:0].copy(),
    obs_target_feat=ds.obs_target_feat[:0].copy(), obs_target_uv=ds.obs_target_uv[:0].copy(),
)
print("filtered static obs:", len(keep_f), "of", len(ds.obs_static_frame), flush=True)
est = VILTT(ds2, Config(), seed=0, use_target=False)
rec = est.run()
m = compute_metrics(ds2, rec)
print(f"VINS on GT-cleaned static: imu_pos={m['imu_pos_rmse']:.4f} imu_orient={m['imu_orient_rmse']:.2f}", flush=True)
