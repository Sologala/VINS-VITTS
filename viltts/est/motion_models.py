"""Target stochastic motion models (paper Section III-C).

Target error-state layout (12): [T dtheta (3), T dw (3), G dpT (3), T dvT (3)].
Only Model 2 (constant local linear velocity) is implemented for the minimal
loop; Model 1 / Model 3 follow the same pattern.
"""
from __future__ import annotations

import numpy as np

from viltts.lie import quat_2_Rot, quat_exp, quat_multiply


class Model2:
    """Constant local linear velocity + constant angular velocity (local frame)."""

    # error-state block order
    IDX_THETA = slice(0, 3)
    IDX_OMEGA = slice(3, 6)
    IDX_POS = slice(6, 9)
    IDX_VEL = slice(9, 12)

    def __init__(self, q_vel: float = 0.01, q_omega: float = 0.001):
        # continuous-time noise PSD: v_dot = n_tv, w_dot = n_tw.
        # Tuned to the actual target motion (~0.12 m/s^2 local accel rms,
        # ~0.027 rad/s^2 angular accel rms); q ~= rms^2 * correlation_time.
        self.Qc = np.diag([q_omega] * 3 + [q_vel] * 3)

    def propagate_nominal(self, q_TG, omega_T, p_T, v_T, dt):
        """Nominal target state propagation over dt."""
        q_new = quat_exp(omega_T * dt)
        q_new = quat_multiply(q_new, q_TG)
        R_GT = quat_2_Rot(q_TG).T  # target -> global
        p_new = p_T + R_GT @ v_T * dt
        return q_new, omega_T, p_new, v_T

    def continuous_F(self, q_TG, omega_T, v_T):
        """12x12 error-state dynamics F."""
        R_GT = quat_2_Rot(q_TG).T  # target -> global
        F = np.zeros((12, 12))
        F[self.IDX_THETA, self.IDX_THETA] = -_skew(omega_T)
        F[self.IDX_THETA, self.IDX_OMEGA] = np.eye(3)
        F[self.IDX_POS, self.IDX_THETA] = -R_GT @ _skew(v_T)
        F[self.IDX_POS, self.IDX_VEL] = R_GT
        return F

    def continuous_G(self):
        """12x6 noise input (order: [n_tw; n_tv])."""
        G = np.zeros((12, 6))
        G[self.IDX_OMEGA, 0:3] = np.eye(3)
        G[self.IDX_VEL, 3:6] = np.eye(3)
        return G


class Model1:
    """Constant global linear velocity + constant angular velocity."""

    def __init__(self, q_vel: float = 2.0, q_omega: float = 2.0):
        self.Qc = np.diag([q_omega] * 3 + [q_vel] * 3)

    def propagate_nominal(self, q_TG, omega_T, p_T, v_T_global, dt):
        q_new = quat_multiply(quat_exp(omega_T * dt), q_TG)
        p_new = p_T + v_T_global * dt
        return q_new, omega_T, p_new, v_T_global

    def continuous_F(self, q_TG, omega_T, v_T_global):
        F = np.zeros((12, 12))
        F[0:3, 0:3] = -_skew(omega_T)
        F[0:3, 3:6] = np.eye(3)
        F[6:9, 9:12] = np.eye(3)
        return F


def _skew(v):
    v = np.asarray(v, dtype=float).reshape(3)
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
