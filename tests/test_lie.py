import numpy as np

from viltts.lie import (
    skew,
    quat_2_Rot,
    Rot_2_quat,
    quat_multiply,
    quat_inv,
    quat_exp,
    quat_log,
    quat_error,
    boxplus_quat,
    rot_error,
    rotate,
)

rng = np.random.default_rng(0)


def test_orthonormal():
    for _ in range(50):
        q = np.random.randn(4)
        q /= np.linalg.norm(q)
        R = quat_2_Rot(q)
        assert np.allclose(R @ R.T, np.eye(3), atol=1e-9)
        assert np.isclose(np.linalg.det(R), 1.0, atol=1e-9)


def test_known_rotation():
    # 90 deg about z. JPL maps G -> I.
    q = np.array([0, 0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
    R = quat_2_Rot(q)
    # Rotating the *frame* +90deg about z: a fixed vector's coords in the new
    # frame are Rz(-90) applied. Rz(-90)[1,0,0] = [0,-1,0].
    v = R @ np.array([1.0, 0.0, 0.0])
    assert np.allclose(v, [0.0, -1.0, 0.0], atol=1e-9), v
    # z axis unchanged
    assert np.allclose(R @ np.array([0, 0, 1.0]), [0, 0, 1.0], atol=1e-9)


def test_roundtrip():
    for _ in range(50):
        q = np.random.randn(4)
        q /= np.linalg.norm(q)
        q2 = Rot_2_quat(quat_2_Rot(q))
        assert np.allclose(q, q2, atol=1e-9) or np.allclose(q, -q2, atol=1e-9)


def test_composition():
    for _ in range(50):
        p = np.random.randn(4)
        p /= np.linalg.norm(p)
        r = np.random.randn(4)
        r /= np.linalg.norm(r)
        q = quat_multiply(p, r)
        assert np.allclose(quat_2_Rot(q), quat_2_Rot(p) @ quat_2_Rot(r), atol=1e-9)


def test_exp_log_roundtrip():
    for _ in range(50):
        axis = np.random.randn(3)
        axis /= np.linalg.norm(axis)
        ang = np.random.uniform(0, np.pi - 0.01)
        phi = axis * ang
        q = quat_exp(phi)
        phi2 = quat_log(q)
        assert np.allclose(phi, phi2, atol=1e-8)


def test_error_and_boxplus():
    for _ in range(50):
        q_hat = np.random.randn(4)
        q_hat /= np.linalg.norm(q_hat)
        dtheta = np.random.randn(3) * 0.5
        q = boxplus_quat(q_hat, dtheta)
        dtheta_recovered = quat_error(q, q_hat)
        assert np.allclose(dtheta, dtheta_recovered, atol=1e-9)


def test_rot_error():
    q_gt = np.array([0, 0, np.sin(0.1), np.cos(0.1)])
    q_est = np.array([0, 0, 0, 1.0])
    e = rot_error(quat_2_Rot(q_gt), quat_2_Rot(q_est))
    # error should be ~0.2 about z (local frame)
    assert np.allclose(e, [0, 0, 0.2], atol=1e-9), e


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"PASS {name}")
    print("all tests passed")
