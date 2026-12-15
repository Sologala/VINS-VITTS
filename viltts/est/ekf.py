"""Standard EKF update (efficient Kalman form)."""
from __future__ import annotations

import numpy as np


def ekf_update(state, r: np.ndarray, H: np.ndarray, R: np.ndarray) -> np.ndarray:
    """P = P - K H P (equivalent to Joseph form for the optimal gain), symmetrized."""
    P = state.P
    S = H @ P @ H.T + R
    S = 0.5 * (S + S.T)
    S += 1e-10 * np.eye(S.shape[0])
    K = P @ H.T @ np.linalg.inv(S)
    dx = K @ r
    P_new = P - K @ (H @ P)
    state.P = 0.5 * (P_new + P_new.T)
    state.update(dx)
    return dx
