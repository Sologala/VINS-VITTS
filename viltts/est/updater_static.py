"""Static-feature MSCKF update (nullspace-projected)."""
from __future__ import annotations

import numpy as np

from viltts.lie import quat_2_Rot, skew
from viltts.est.measurement import meas_and_jac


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


def feature_residual(state, observations, K, pixel_noise, extr_left, extr_right):
    """Returns (r_proj, H_proj) for one static feature, or None if unusable."""
    if len(observations) < 3:
        return None

    G_pf = triangulate(state, observations, K, extr_left, extr_right)

    r_all, Hx_all, Hf_all = [], [], []
    for clone_idx, cam_idx, uv in observations:
        q_IG, p_I = state.clones[clone_idx][1], state.clones[clone_idx][2]
        extr = extr_left if cam_idx == 0 else extr_right
        z_hat, H_theta, H_p, H_XG = meas_and_jac(q_IG, p_I, G_pf, extr, K)
        r_all.append(np.asarray(uv) - z_hat)
        Hx = np.zeros((2, state.dim))
        ci = state.clone_idx(clone_idx)
        Hx[:, ci.start : ci.start + 3] = H_theta
        Hx[:, ci.start + 3 : ci.start + 6] = H_p
        Hx_all.append(Hx)
        Hf_all.append(H_XG)

    r = np.concatenate(r_all)
    Hx = np.vstack(Hx_all)
    Hf = np.vstack(Hf_all)

    U, s, Vt = np.linalg.svd(Hf, full_matrices=True)
    rank = int(np.sum(s > 1e-9 * max(s[0], 1.0)))
    Q2 = U[:, rank:]
    if Q2.shape[1] == 0:
        return None

    r_proj = Q2.T @ r
    H_proj = Q2.T @ Hx
    return r_proj, H_proj
