"""Numerical (finite-difference) checks of the VILTT Jacobians and propagation.

These tests pin down the conventions (JPL quaternion, error-state ordering,
camera/IMU extrinsic, target feature frame) that were validated by hand during
development.
"""
import numpy as np

from viltts.lie import (
    boxplus_quat,
    quat_norm,
    quat_2_Rot,
    quat_error,
    quat_exp,
)
from viltts.config import Config
from viltts.est.state import State
from viltts.est.propagator import Propagator, van_loan
from viltts.est.motion_models import Model2
from viltts.est.measurement import meas_and_jac
from viltts.est.updater_target import rep_point_residual, target_feature_residual

K = np.array([[500.0, 0, 320], [0, 500, 240], [0, 0, 1]])
EXTL = (np.array([0.0, 0, 0, 1]), np.array([-0.05, 0, 0]))
EXTR = (np.array([0.0, 0, 0, 1]), np.array([0.05, 0, 0]))
EPS = 1e-6


def _onehot(n, j):
    v = np.zeros(n)
    v[j] = 1.0
    return v


def test_measurement_jacobians():
    rng = np.random.default_rng(0)
    q_IG = quat_norm(rng.standard_normal(4))
    p_I = rng.standard_normal(3)
    X_G = rng.standard_normal(3) + 5 * np.array([0, 0, 1])
    z, H_theta, H_p, H_XG = meas_and_jac(q_IG, p_I, X_G, EXTL, K)

    for j in range(3):
        d = EPS * _onehot(3, j)
        fd = (meas_and_jac(boxplus_quat(q_IG, d), p_I, X_G, EXTL, K)[0]
              - meas_and_jac(boxplus_quat(q_IG, -d), p_I, X_G, EXTL, K)[0]) / (2 * EPS)
        assert np.allclose(fd, H_theta[:, j], atol=1e-4)
        fd = (meas_and_jac(q_IG, p_I + d, X_G, EXTL, K)[0]
              - meas_and_jac(q_IG, p_I - d, X_G, EXTL, K)[0]) / (2 * EPS)
        assert np.allclose(fd, H_p[:, j], atol=1e-4)
        fd = (meas_and_jac(q_IG, p_I, X_G + d, EXTL, K)[0]
              - meas_and_jac(q_IG, p_I, X_G - d, EXTL, K)[0]) / (2 * EPS)
        assert np.allclose(fd, H_XG[:, j], atol=1e-4)


def test_propagation_jacobian():
    rng = np.random.default_rng(1)
    cfg = Config()
    model = Model2()
    prop = Propagator(cfg, model, np.array([0, 0, 9.81]))

    def make():
        s = State()
        s.q_IG = quat_norm(rng.standard_normal(4))
        s.b_gyro = np.zeros(3); s.b_acc = np.zeros(3)
        s.v_I = rng.standard_normal(3); s.p_I = rng.standard_normal(3)
        s.target_initialized = True
        s.q_TG = quat_norm(rng.standard_normal(4))
        s.omega_T = rng.standard_normal(3)
        s.p_T = rng.standard_normal(3); s.v_T = rng.standard_normal(3)
        s.P = np.eye(27)
        return s

    rng2 = np.random.default_rng(99)
    gyro_m = rng2.standard_normal(3); acc_m = rng2.standard_normal(3)
    dt = 0.005

    s0 = make()
    # zero target process noise so the comparison is deterministic
    prop.model.Qc = np.zeros((6, 6))

    def err_state(s, s_ref):
        e = np.zeros(27)
        e[0:3] = quat_error(s.q_IG, s_ref.q_IG)
        e[3:6] = s.b_gyro - s_ref.b_gyro
        e[6:9] = s.v_I - s_ref.v_I
        e[9:12] = s.b_acc - s_ref.b_acc
        e[12:15] = s.p_I - s_ref.p_I
        e[15:18] = quat_error(s.q_TG, s_ref.q_TG)
        e[18:21] = s.omega_T - s_ref.omega_T
        e[21:24] = s.p_T - s_ref.p_T
        e[24:27] = s.v_T - s_ref.v_T
        return e

    def prop_nominal(s):
        sp = State()
        sp.__dict__.update({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in s.__dict__.items()})
        sp.P = np.eye(27)
        sp.clones = []
        prop.propagate_step(sp, gyro_m, acc_m, dt)
        return sp

    ref = prop_nominal(s0)
    J_fd = np.zeros((27, 27))
    for j in range(27):
        sp = State()
        sp.__dict__.update({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in s0.__dict__.items()})
        sp.P = np.eye(27); sp.clones = []
        dx = EPS * _onehot(27, j)
        sp.q_IG = boxplus_quat(sp.q_IG, dx[0:3]); sp.b_gyro += dx[3:6]
        sp.v_I += dx[6:9]; sp.b_acc += dx[9:12]; sp.p_I += dx[12:15]
        sp.q_TG = boxplus_quat(sp.q_TG, dx[15:18]); sp.omega_T += dx[18:21]
        sp.p_T += dx[21:24]; sp.v_T += dx[24:27]
        out = prop_nominal(sp)
        J_fd[:, j] = err_state(out, ref) / EPS

    # analytic Phi
    R = quat_2_Rot(s0.q_IG)
    gyro_hat = gyro_m - s0.b_gyro; acc_hat = acc_m - s0.b_acc
    F_imu, _ = prop._imu_FG(gyro_hat, acc_hat, R)
    Phi_imu, _ = van_loan(F_imu, np.zeros((15, 12)), np.zeros((12, 12)), dt)
    F_t = model.continuous_F(s0.q_TG, s0.omega_T, s0.v_T)
    Phi_t, _ = van_loan(F_t, np.zeros((12, 6)), np.zeros((6, 6)), dt)
    assert np.allclose(J_fd[0:15, 0:15], Phi_imu, atol=1e-3)
    assert np.allclose(J_fd[15:27, 15:27], Phi_t, atol=1e-3)
    assert np.allclose(J_fd[0:15, 15:27], 0, atol=1e-6)
    assert np.allclose(J_fd[15:27, 0:15], 0, atol=1e-6)


def _valid_state():
    s = State()
    s.q_IG = np.array([0.0, 0, 0, 1])
    s.p_I = np.zeros(3)
    s.add_clone(0.0, s.q_IG.copy(), s.p_I.copy())
    s.target_initialized = True
    s.p_T = np.array([0.4, 0.2, 4.8])
    s.q_TG = quat_exp(np.array([0.1, -0.2, 0.3]))
    pf = quat_2_Rot(s.q_TG) @ (np.array([0.5, 0.3, 5.0]) - s.p_T)
    s.target_feats = [pf]
    s.P = np.eye(s.dim)
    return s


def test_target_update_jacobians():
    s = _valid_state()
    obs = [(0, 0, np.array([320.0, 240.0]))]
    r0, H = target_feature_residual(s, 0, obs, K, EXTL, EXTR)

    def perturbed(fn):
        s2 = _valid_state()
        fn(s2)
        r, _ = target_feature_residual(s2, 0, obs, K, EXTL, EXTR)
        return (r - r0) / EPS

    checks = {
        "clone_theta": ([15, 16, 17], lambda s2, j: s2.clones.__setitem__(
            0, (0.0, boxplus_quat(s2.clones[0][1], EPS * _onehot(3, j)), s2.clones[0][2]))),
        "clone_p": ([18, 19, 20], lambda s2, j: s2.clones.__setitem__(
            0, (0.0, s2.clones[0][1], s2.clones[0][2] + EPS * _onehot(3, j)))),
        "tgt_theta": ([21, 22, 23], lambda s2, j: setattr(
            s2, "q_TG", boxplus_quat(s2.q_TG, EPS * _onehot(3, j)))),
        "tgt_p": ([27, 28, 29], lambda s2, j: setattr(s2, "p_T", s2.p_T + EPS * _onehot(3, j))),
        "feat": ([33, 34, 35], lambda s2, j: s2.target_feats.__setitem__(
            0, s2.target_feats[0] + EPS * _onehot(3, j))),
    }
    for name, (idx, fn) in checks.items():
        H_fd = np.column_stack([perturbed(lambda s2, j=j: fn(s2, j)) for j in range(3)])
        # residual r = z - z_hat -> dr/dx = -dz_hat/dx = -H
        assert np.allclose(H_fd, -H[:, idx], atol=1e-3), name


def test_rep_point_jacobian():
    s = _valid_state()
    obs = [(0, 0, np.array([320.0, 240.0])), (0, 1, np.array([310.0, 240.0]))]
    r0, H = rep_point_residual(s, obs, K, EXTL, EXTR)

    def perturbed(fn):
        s2 = _valid_state()
        fn(s2)
        r, _ = rep_point_residual(s2, obs, K, EXTL, EXTR)
        return (r - r0) / EPS

    H_fd = np.column_stack([
        perturbed(lambda s2, j=j: setattr(s2, "p_T", s2.p_T + EPS * _onehot(3, j)))
        for j in range(3)
    ])
    assert np.allclose(H_fd, -H[:, [27, 28, 29]], atol=1e-3)


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all Jacobian checks passed")
