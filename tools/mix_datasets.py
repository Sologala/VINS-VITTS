"""Diagnostic: mix static/target observation streams from two datasets.

usage: mix_datasets.py <ds_A> <ds_B> <out>
  static obs from A, target obs from B, GT from B.
"""
import sys
import numpy as np

from viltts.sim.dataset import Dataset

a = Dataset.load(sys.argv[1])
b = Dataset.load(sys.argv[2])
out = sys.argv[3]

assert len(a.frame_t) == len(b.frame_t)

ds = Dataset(
    meta=dict(b.meta),
    imu_t=b.imu_t, imu_gyro=b.imu_gyro, imu_acc=b.imu_acc,
    imu_bias_gyro=b.imu_bias_gyro, imu_bias_acc=b.imu_bias_acc,
    imu_q=b.imu_q, imu_p=b.imu_p, imu_v=b.imu_v,
    K=b.K, ext_left_q=b.ext_left_q, ext_left_p=b.ext_left_p,
    ext_right_q=b.ext_right_q, ext_right_p=b.ext_right_p,
    frame_t=b.frame_t, frame_q_IG=b.frame_q_IG, frame_p_I=b.frame_p_I,
    frame_v_I=b.frame_v_I, frame_q_TG=b.frame_q_TG, frame_p_T=b.frame_p_T,
    frame_v_T=b.frame_v_T, frame_w_T=b.frame_w_T, frame_tgt_center=b.frame_tgt_center,
    obs_static_frame=a.obs_static_frame, obs_static_cam=a.obs_static_cam,
    obs_static_feat=a.obs_static_feat, obs_static_uv=a.obs_static_uv,
    obs_target_frame=b.obs_target_frame, obs_target_cam=b.obs_target_cam,
    obs_target_feat=b.obs_target_feat, obs_target_uv=b.obs_target_uv,
)
ds.save(out)
print("saved", out)
