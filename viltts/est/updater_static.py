"""Static-feature MSCKF update (nullspace-projected)."""
from __future__ import annotations

import numpy as np

from viltts.lie import quat_2_Rot, skew
from viltts.est.measurement import meas_and_jac
from viltts.est.ekf import mahalanobis_gate


def triangulate(state, observations, K, extr_left, extr_right):
    """Linear (DLT) triangulation of a static feature from multiple views.

    observations: list of (clone_idx, cam_idx, uv)
    """
    A, b = [], []
    for clone_idx, cam_idx, uv in observations:
        q_IG, p_I = state.clones[clone_idx][1], state.clones[clone_idx][2]
        extr = extr_left if cam_idx == 0 else extr_right
        R_CI = quat_2_Rot(extr[0])
        R_IG = quat_2_Rot(q_IG)
        R_CG = R_CI @ R_IG
        p_CG = p_I + R_IG.T @ extr[1]
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        br = np.array([(uv[0] - cx) / fx, (uv[1] - cy) / fy, 1.0])
        bx = skew(br)
        A.append(bx @ R_CG)
        b.append(bx @ R_CG @ p_CG)
    A = np.vstack(A)
    b = np.concatenate(b)
    X, *_ = np.linalg.lstsq(A, b, rcond=None)
    return X


def feature_residual(state, observations, K, pixel_noise, extr_left, extr_right,
                     gate_p=0.99, max_drop_frac=0.5):
    """Returns (r_proj, H_proj) for one static feature, or None if unusable.

    Per-observation Mahalanobis gating is applied on the RAW residuals (before
    the nullspace projection, where each 2-row block still corresponds to one
    observation); features that still fail the gate are rejected entirely.
    """
    if len(observations) < 3:
        return None

    G_pf = triangulate(state, observations, K, extr_left, extr_right)

    raw = []  # (r_i (2,), Hx_i (2, dim), Hf_i (2,3))
    for clone_idx, cam_idx, uv in observations:
        q_IG, p_I = state.clones[clone_idx][1], state.clones[clone_idx][2]
        extr = extr_left if cam_idx == 0 else extr_right
        z_hat, H_theta, H_p, H_XG = meas_and_jac(q_IG, p_I, G_pf, extr, K)
        r_i = np.asarray(uv, dtype=float) - z_hat
        Hx = np.zeros((2, state.dim))
        ci = state.clone_idx(clone_idx)
        Hx[:, ci.start : ci.start + 3] = H_theta
        Hx[:, ci.start + 3 : ci.start + 6] = H_p
        raw.append((r_i, Hx, H_XG))

    # ---- per-observation iterative gating ----
    idx = list(range(len(raw)))
    R_i = pixel_noise**2 * np.eye(2)
    min_keep = max(4, int(len(raw) * (1.0 - max_drop_frac)))
    ok = True
    while True:
        r = np.concatenate([raw[i][0] for i in idx])
        Hx = np.vstack([raw[i][1] for i in idx])
        R = pixel_noise**2 * np.eye(len(r))
        _, _, ok = mahalanobis_gate(r, Hx, state.P, R, gate_p)
        if ok or len(idx) <= min_keep:
            break
        m_i = []
        for i in idx:
            rr, HH, _ = raw[i]
            S = HH @ state.P @ HH.T + R_i + 1e-10 * np.eye(2)
            m_i.append(float(rr @ np.linalg.solve(S, rr)))
        idx.pop(int(np.argmax(m_i)))
    if not ok:
        return None

    r = np.concatenate([raw[i][0] for i in idx])
    Hx = np.vstack([raw[i][1] for i in idx])
    Hf = np.vstack([raw[i][2] for i in idx])

    U, s, Vt = np.linalg.svd(Hf, full_matrices=True)
    rank = int(np.sum(s > 1e-9 * max(s[0], 1.0)))
    Q2 = U[:, rank:]
    if Q2.shape[1] == 0:
        return None

    r_proj = Q2.T @ r
    H_proj = Q2.T @ Hx
    return r_proj, H_proj
