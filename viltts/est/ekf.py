"""Standard EKF update (efficient Kalman form) + Mahalanobis gating."""
from __future__ import annotations

import numpy as np
from scipy.stats import chi2


def mahalanobis_gate(r, H, P, R, p=0.99):
    """Chi-square gate: True if the residual is consistent with the filter."""
    S = H @ P @ H.T + R
    S = 0.5 * (S + S.T)
    S += 1e-10 * np.eye(S.shape[0])
    m = float(r @ np.linalg.solve(S, r))
    th = chi2.ppf(p, len(r))
    return m, th, m < th


def iterative_gate(r, H, P, R, p=0.99, block=2, max_drop_frac=0.5):
    """Iteratively drop the most-inconsistent 2-row blocks until the chi-square
    gate passes (or the drop limit is reached). Returns the pruned (r, H, R),
    or None if the gate still fails at the drop limit (reject the update)."""
    min_len = max(4, int(len(r) * (1.0 - max_drop_frac)))
    _, _, ok = mahalanobis_gate(r, H, P, R, p)
    while len(r) > min_len and not ok:
        ms = []
        for i in range(0, len(r) - block + 1, block):
            rr = r[i:i + block]
            HH = H[i:i + block]
            RR = R[i:i + block, i:i + block]
            S = HH @ P @ HH.T + RR + 1e-10 * np.eye(block)
            ms.append(float(rr @ np.linalg.solve(S, rr)))
        if not ms:
            break
        j = int(np.argmax(ms)) * block
        r = np.delete(r, slice(j, j + block), 0)
        H = np.delete(H, slice(j, j + block), 0)
        R = np.delete(np.delete(R, slice(j, j + block), 0), slice(j, j + block), 1)
        _, _, ok = mahalanobis_gate(r, H, P, R, p)
    if not ok:
        return None
    return r, H, R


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
