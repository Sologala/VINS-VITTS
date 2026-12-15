"""EKF state manager for the VILTT estimator (nominal values + covariance).

Error-state layout (block offsets into the covariance matrix):
  [0:15)                IMU:  dtheta (3), dbg (3), dv (3), dba (3), dp (3)
  [15:15+6M)            M clones: dtheta (3), dp (3) each
  [15+6M:15+6M+12)      target: dtheta_T (3), dw_T (3), dp_T (3), dv_T (3)
  [rest)                K target features (SLAM-style), 3 each
"""
from __future__ import annotations

import numpy as np

IMU_DIM = 15
CLONE_DIM = 6
TARGET_DIM = 12
FEAT_DIM = 3


class State:
    def __init__(self):
        # IMU nominal
        self.q_IG = np.array([0.0, 0.0, 0.0, 1.0])
        self.b_gyro = np.zeros(3)
        self.v_I = np.zeros(3)
        self.b_acc = np.zeros(3)
        self.p_I = np.zeros(3)

        self.clones = []  # list of (t, q_IG, p_I)
        self.clone_times = []

        # target nominal
        self.target_initialized = False
        self.q_TG = np.array([0.0, 0.0, 0.0, 1.0])
        self.omega_T = np.zeros(3)
        self.p_T = np.zeros(3)
        self.v_T = np.zeros(3)

        self.target_feats = []  # list of (3,) in target body frame

        self.P = None  # covariance (set at init)

    # ---- index helpers ----
    def imu_idx(self):
        return slice(0, IMU_DIM)

    def clone_idx(self, i):
        s = IMU_DIM + CLONE_DIM * i
        return slice(s, s + CLONE_DIM)

    def target_idx(self):
        s = IMU_DIM + CLONE_DIM * len(self.clones)
        return slice(s, s + TARGET_DIM)

    def feat_idx(self, i):
        s = IMU_DIM + CLONE_DIM * len(self.clones) + TARGET_DIM + FEAT_DIM * i
        return slice(s, s + FEAT_DIM)

    @property
    def dim(self):
        return IMU_DIM + CLONE_DIM * len(self.clones) + TARGET_DIM + FEAT_DIM * len(self.target_feats)

    # ---- covariance maintenance ----
    def _ensure_P(self):
        if self.P is None:
            self.P = np.eye(self.dim)
        return self.P

    def add_clone(self, t, q_IG, p_I):
        """Insert a new clone pose (after existing clones, before target/features)."""
        self._ensure_P()
        n = self.dim
        pos = IMU_DIM + CLONE_DIM * len(self.clones)  # insertion offset
        # J maps old state (n) -> new state (n+6), shifting blocks at >= pos by +6
        J = np.zeros((n + CLONE_DIM, n))
        for i in range(n):
            new_i = i if i < pos else i + CLONE_DIM
            J[new_i, i] = 1.0
        # clone error = [dtheta_clone, dp_clone] = [imu dtheta, imu dp]
        J[pos + 0 : pos + 3, 0:3] = np.eye(3)
        J[pos + 3 : pos + 6, 12:15] = np.eye(3)
        self.P = J @ self.P @ J.T
        self.P = 0.5 * (self.P + self.P.T)
        self.clones.append((t, q_IG.copy(), p_I.copy()))
        self.clone_times.append(t)

    def drop_oldest_clone(self):
        self._ensure_P()
        if not self.clones:
            return
        i = self.clone_idx(0)
        keep = np.ones(self.dim, dtype=bool)
        keep[i] = False
        self.P = self.P[np.ix_(keep, keep)]
        self.clones.pop(0)
        self.clone_times.pop(0)

    def add_target_feat(self, pos, prior_var=0.5):
        """Add a target feature (per-axis position std = sqrt(prior_var) m)."""
        self._ensure_P()
        n = self.dim
        self.P = _augment_block(self.P, n, FEAT_DIM, eye_block=False, prior_var=prior_var)
        self.target_feats.append(pos.copy())

    def drop_target_feat(self, i):
        self._ensure_P()
        idx = self.feat_idx(i)
        keep = np.ones(self.dim, dtype=bool)
        keep[idx] = False
        self.P = self.P[np.ix_(keep, keep)]
        self.target_feats.pop(i)

    def update(self, dx: np.ndarray):
        """Apply error-state correction dx to the nominal state."""
        from viltts.lie import quat_exp, quat_multiply, quat_norm

        dx = np.asarray(dx, dtype=float)

        i = self.imu_idx()
        d = dx[i]
        self.q_IG = quat_norm(quat_multiply(quat_exp(d[0:3]), self.q_IG))
        self.b_gyro += d[3:6]
        self.v_I += d[6:9]
        self.b_acc += d[9:12]
        self.p_I += d[12:15]

        for c in range(len(self.clones)):
            j = self.clone_idx(c)
            d = dx[j]
            t, q, p = self.clones[c]
            q = quat_norm(quat_multiply(quat_exp(d[0:3]), q))
            p = p + d[3:6]
            self.clones[c] = (t, q, p)

        if self.target_initialized:
            t = self.target_idx()
            d = dx[t]
            self.q_TG = quat_norm(quat_multiply(quat_exp(d[0:3]), self.q_TG))
            self.omega_T += d[3:6]
            self.p_T += d[6:9]
            self.v_T += d[9:12]

        for f in range(len(self.target_feats)):
            j = self.feat_idx(f)
            self.target_feats[f] = self.target_feats[f] + dx[j]


def _augment_block(P, n, block_dim, eye_block=True, prior_var=1.0):
    Pn = np.zeros((n + block_dim, n + block_dim))
    Pn[:n, :n] = P
    if eye_block:
        Pn[n:, n:] = np.eye(block_dim)
    else:
        Pn[n:, n:] = prior_var * np.eye(block_dim)  # prior variance for new feature
    return Pn
