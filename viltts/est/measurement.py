"""Pinhole measurement model and Jacobians shared by the updaters.

Camera pose from IMU pose + extrinsic:
    R_CG = R_CI R_IG,   p_CG = p_I + R_IG^T p_CI
Point in camera frame:
    X_C = R_CI (R_IG (X_G - p_I) - p_CI)
"""
from __future__ import annotations

import numpy as np

from viltts.lie import quat_2_Rot, skew


def camera_pose(q_IG, p_I, extr):
    q_CI, p_CI = extr
    R_IG = quat_2_Rot(q_IG)
    R_CI = quat_2_Rot(q_CI)
    q_CG = None  # not needed in matrix form
    R_CG = R_CI @ R_IG
    p_CG = p_I + R_IG.T @ p_CI
    return R_CG, p_CG


def cam_point(q_IG, p_I, X_G, extr):
    """X_C = R_CI (R_IG (X_G - p_I) - p_CI)."""
    q_CI, p_CI = extr
    R_IG = quat_2_Rot(q_IG)
    R_CI = quat_2_Rot(q_CI)
    return R_CI @ (R_IG @ (X_G - p_I) - p_CI)


def project(X_C, K):
    x, y, z = X_C
    return np.array([K[0, 0] * x / z + K[0, 2], K[1, 1] * y / z + K[1, 2]])


def dh_dXc(X_C, K):
    x, y, z = X_C
    fx, fy = K[0, 0], K[1, 1]
    return np.array([[fx / z, 0.0, -fx * x / (z * z)], [0.0, fy / z, -fy * y / (z * z)]])


def meas_and_jac(q_IG, p_I, X_G, extr, K):
    """Returns (z_hat (2,), H_theta (2x3), H_p (2x3), H_XG (2x3))."""
    q_CI, p_CI = extr
    R_IG = quat_2_Rot(q_IG)
    R_CI = quat_2_Rot(q_CI)
    X_C = R_CI @ (R_IG @ (X_G - p_I) - p_CI)
    z = project(X_C, K)
    Hp = dh_dXc(X_C, K)
    H_XG = Hp @ R_CI @ R_IG
    H_theta = Hp @ R_CI @ skew(R_IG @ (X_G - p_I))
    H_p = -Hp @ R_CI @ R_IG
    return z, H_theta, H_p, H_XG
