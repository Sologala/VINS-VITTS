"""IMU + target propagation (nominal + covariance)."""
from __future__ import annotations

import numpy as np

from viltts.lie import quat_2_Rot, quat_exp, quat_multiply, quat_norm, skew
from viltts.config import Config
from viltts.est import state as st


def van_loan(F: np.ndarray, G: np.ndarray, Qc: np.ndarray, dt: float):
    """Discretize x_dot = F x + G w, Qc, over dt -> (Phi, Qd).

    Taylor series for Phi (4th order) and 2nd-order expansion for Qd; accurate
    for the small IMU steps used here and much faster than matrix exponential.
    """
    n = F.shape[0]
    Fd = F * dt
    Phi = np.eye(n) + Fd
    acc = Fd
    for k in range(2, 5):
        acc = acc @ Fd / k
        Phi = Phi + acc
    GQG = G @ Qc @ G.T
    Qd = GQG * dt + (F @ GQG + GQG @ F.T) * (dt * dt / 2.0)
    Qd = 0.5 * (Qd + Qd.T)
    return Phi, Qd


class Propagator:
    def __init__(self, cfg: Config, model, gravity: np.ndarray):
        self.cfg = cfg
        self.model = model
        self.g = gravity
        imu = cfg.imu
        # white-noise terms scale with dt (sigma_d^2 * dt -> continuous PSD);
        # bias random-walk terms are rate noises (PSD = sigma_rw^2).
        self._gyro_noise2 = imu.gyro_noise**2
        self._accel_noise2 = imu.accel_noise**2
        self._gyro_rw2 = imu.gyro_rw**2
        self._accel_rw2 = imu.accel_rw**2

    def _imu_FG(self, gyro_hat, acc_hat, R):
        """F_imu (15x15) and G_imu (15x12) at the linearization point."""
        F = np.zeros((15, 15))
        F[0:3, 0:3] = -skew(gyro_hat)
        F[0:3, 3:6] = -np.eye(3)
        F[6:9, 0:3] = -R.T @ skew(acc_hat)
        F[6:9, 9:12] = -R.T
        F[12:15, 6:9] = np.eye(3)

        G = np.zeros((15, 12))
        G[0:3, 0:3] = -np.eye(3)
        G[3:6, 3:6] = np.eye(3)
        G[6:9, 6:9] = -R.T
        G[9:12, 9:12] = np.eye(3)
        return F, G

    def propagate_step(self, s: st.State, gyro_m, acc_m, dt):
        # ---- nominal IMU propagation ----
        gyro_hat = gyro_m - s.b_gyro
        acc_hat = acc_m - s.b_acc
        q_new = quat_norm(quat_multiply(quat_exp(gyro_hat * dt), s.q_IG))
        R_mid = quat_2_Rot(quat_norm(quat_multiply(quat_exp(gyro_hat * dt / 2.0), s.q_IG)))
        v_new = s.v_I + (R_mid.T @ acc_hat - self.g) * dt
        p_new = s.p_I + 0.5 * (s.v_I + v_new) * dt

        # ---- nominal target propagation ----
        if s.target_initialized:
            q_TG, omega_T, p_T, v_T = self.model.propagate_nominal(
                s.q_TG, s.omega_T, s.p_T, s.v_T, dt
            )
        else:
            q_TG, omega_T, p_T, v_T = s.q_TG, s.omega_T, s.p_T, s.v_T

        # ---- covariance propagation ----
        P = s._ensure_P()
        R = quat_2_Rot(s.q_IG)
        F_imu, G_imu = self._imu_FG(gyro_hat, acc_hat, R)
        Qc_imu = np.diag(
            [
                self._gyro_noise2 * dt, self._gyro_noise2 * dt, self._gyro_noise2 * dt,
                self._gyro_rw2, self._gyro_rw2, self._gyro_rw2,
                self._accel_noise2 * dt, self._accel_noise2 * dt, self._accel_noise2 * dt,
                self._accel_rw2, self._accel_rw2, self._accel_rw2,
            ]
        )
        Phi_imu, Qd_imu = van_loan(F_imu, G_imu, Qc_imu, dt)

        if s.target_initialized:
            F_t = self.model.continuous_F(s.q_TG, s.omega_T, s.v_T)
            G_t = self.model.continuous_G()
            Phi_t, Qd_t = van_loan(F_t, G_t, self.model.Qc, dt)
        else:
            Phi_t, Qd_t = np.eye(st.TARGET_DIM), np.zeros((st.TARGET_DIM, st.TARGET_DIM))

        n = s.dim
        Phi = np.eye(n)
        Qd = np.zeros((n, n))
        ii = s.imu_idx()
        Phi[ii, ii] = Phi_imu
        Qd[ii, ii] = Qd_imu
        if s.target_initialized:
            ti = s.target_idx()
            Phi[ti, ti] = Phi_t
            Qd[ti, ti] = Qd_t

        P = Phi @ P @ Phi.T + Qd
        P = 0.5 * (P + P.T)

        # ---- commit ----
        s.q_IG = q_new
        s.v_I = v_new
        s.p_I = p_new
        s.q_TG = q_TG
        s.omega_T = omega_T
        s.p_T = p_T
        s.v_T = v_T
        s.P = P
