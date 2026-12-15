"""Target measurement residuals (representative point + in-state target features)."""
from __future__ import annotations

import numpy as np

from viltts.lie import quat_2_Rot, skew
from viltts.est.measurement import meas_and_jac


def rep_point_residual(state, observations, K, extr_left, extr_right):
    """Representative point (target origin) -> constrains target position."""
    if not observations:
        return None
    ti = state.target_idx()
    r_all, H_all = [], []
    for clone_idx, cam_idx, uv in observations:
        q_IG, p_I = state.clones[clone_idx][1], state.clones[clone_idx][2]
        extr = extr_left if cam_idx == 0 else extr_right
        z_hat, H_theta, H_p, H_XG = meas_and_jac(q_IG, p_I, state.p_T, extr, K)
        r_all.append(np.asarray(uv, dtype=float) - z_hat)
        H = np.zeros((2, state.dim))
        ci = state.clone_idx(clone_idx)
        H[:, ci.start : ci.start + 3] = H_theta
        H[:, ci.start + 3 : ci.start + 6] = H_p
        H[:, ti.start + 6 : ti.start + 9] = H_XG
        H_all.append(H)
    return np.concatenate(r_all), np.vstack(H_all)


def target_feature_residual(state, feat_idx, observations, K, extr_left, extr_right):
    """In-state target feature (position in target body frame) residual."""
    if not observations:
        return None
    pf_t = state.target_feats[feat_idx]
    R_GT = quat_2_Rot(state.q_TG).T  # target -> global
    ti = state.target_idx()
    fi = state.feat_idx(feat_idx)
    r_all, H_all = [], []
    for clone_idx, cam_idx, uv in observations:
        q_IG, p_I = state.clones[clone_idx][1], state.clones[clone_idx][2]
        extr = extr_left if cam_idx == 0 else extr_right
        X_G = state.p_T + R_GT @ pf_t
        z_hat, H_theta, H_p, H_XG = meas_and_jac(q_IG, p_I, X_G, extr, K)
        r_all.append(np.asarray(uv, dtype=float) - z_hat)
        H = np.zeros((2, state.dim))
        ci = state.clone_idx(clone_idx)
        H[:, ci.start : ci.start + 3] = H_theta
        H[:, ci.start + 3 : ci.start + 6] = H_p
        H[:, ti.start : ti.start + 3] = H_XG @ (-R_GT @ skew(pf_t))
        H[:, ti.start + 6 : ti.start + 9] = H_XG
        H[:, fi] = H_XG @ R_GT
        H_all.append(H)
    return np.concatenate(r_all), np.vstack(H_all)
