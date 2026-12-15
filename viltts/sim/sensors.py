"""Camera and IMU sensor models."""
from __future__ import annotations

import numpy as np

from viltts.lie import quat_2_Rot, quat_multiply
from viltts.config import Config


def camera_intrinsics(cfg: Config) -> np.ndarray:
    w, h = cfg.cam.width, cfg.cam.height
    fx = (w / 2.0) / np.tan(np.deg2rad(cfg.cam.hfov_deg) / 2.0)
    fy = fx  # square pixels
    K = np.array([[fx, 0.0, w / 2.0], [0.0, fy, h / 2.0], [0.0, 0.0, 1.0]])
    return K


def stereo_extrinsics(cfg: Config):
    """Return (q_CI, p_CinI) for left and right cameras (aligned with IMU)."""
    b = cfg.cam.baseline
    q_CI = np.array([0.0, 0.0, 0.0, 1.0])
    left = (q_CI, np.array([-b / 2.0, 0.0, 0.0]))
    right = (q_CI, np.array([b / 2.0, 0.0, 0.0]))
    return left, right


def clean_imu(traj: dict, cfg: Config):
    """True (noise-free) gyro and specific-force from a sampled trajectory.

    gyro  = w_I (body angular velocity)
    acc   = R_IG (a_I + gravity)   (specific force in the body frame)
    """
    q_IG = traj["q_IG"]
    R_IG = np.array([quat_2_Rot(q) for q in q_IG])
    a_I = traj["a_I"]
    acc = np.einsum("nij,nj->ni", R_IG, a_I + cfg.gravity)
    gyro = traj["w_I"]
    return gyro, acc


def camera_pose_from_imu(q_IG: np.ndarray, p_IG: np.ndarray, extrinsics):
    """Camera pose (q_CG, p_CG) from IMU pose and camera extrinsic."""
    q_CI, p_CinI = extrinsics
    q_CG = quat_multiply(q_CI, q_IG)
    R_IG = quat_2_Rot(q_IG)
    p_CG = p_IG + R_IG.T @ p_CinI
    return q_CG, p_CG
