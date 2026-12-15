"""Lie-group / quaternion utilities in JPL convention.

The estimator follows the paper (Eckenhoff et al., RA-L 2019) which is built
on the MSCKF (Mourikis & Roumeliotis 2007) and therefore uses the *JPL*
quaternion convention:

    q = [qv; qw]  with qw the scalar part, ||q|| = 1.

    ^G_I q  (written G_I qbar in the paper) parameterizes the rotation matrix
    G_I R which maps a vector expressed in the global frame {G} into the
    current inertial/body frame {I}:

        I p = G_I R * G p

Rotation matrix (JPL):
    C(q) = (2 qw^2 - 1) I3 - 2 qw [qv]_x + 2 qv qv^T

Error state:  q = delta_q (x) q_hat  with  delta_q ~= [delta_theta/2; 1],
where delta_theta is the (small) rotation error expressed in the local frame.
"""

from __future__ import annotations

import numpy as np


def skew(v: np.ndarray) -> np.ndarray:
    """Skew-symmetric matrix of a 3-vector."""
    v = np.asarray(v, dtype=float).reshape(3)
    return np.array(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ]
    )


def quat_2_Rot(q: np.ndarray) -> np.ndarray:
    """JPL quaternion (4,) -> rotation matrix (3,3), maps {G} -> {I}."""
    q = np.asarray(q, dtype=float).reshape(4)
    qv = q[:3]
    qw = q[3]
    R = (2.0 * qw * qw - 1.0) * np.eye(3) - 2.0 * qw * skew(qv) + 2.0 * np.outer(qv, qv)
    return R


def Rot_2_quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix (3,3) -> JPL quaternion (4,), [qv; qw].

    Uses Shepperd's method with JPL off-diagonal relations:
        4 qw qx = R12 - R21,  4 qx qy = R01 + R10,
        4 qw qy = R20 - R02,  4 qx qz = R02 + R20,
        4 qw qz = R01 - R10,  4 qy qz = R12 + R21.
    """
    R = np.asarray(R, dtype=float).reshape(3, 3)
    # squares of (2 qw, 2 qx, 2 qy, 2 qz)
    s = np.array(
        [
            1.0 + R[0, 0] + R[1, 1] + R[2, 2],
            1.0 + R[0, 0] - R[1, 1] - R[2, 2],
            1.0 - R[0, 0] + R[1, 1] - R[2, 2],
            1.0 - R[0, 0] - R[1, 1] + R[2, 2],
        ]
    )
    i = int(np.argmax(s))
    q = np.empty(4)
    if i == 0:
        q[3] = 0.5 * np.sqrt(s[0])
        q[0] = (R[1, 2] - R[2, 1]) / (4.0 * q[3])
        q[1] = (R[2, 0] - R[0, 2]) / (4.0 * q[3])
        q[2] = (R[0, 1] - R[1, 0]) / (4.0 * q[3])
    elif i == 1:
        q[0] = 0.5 * np.sqrt(s[1])
        q[3] = (R[1, 2] - R[2, 1]) / (4.0 * q[0])
        q[1] = (R[0, 1] + R[1, 0]) / (4.0 * q[0])
        q[2] = (R[0, 2] + R[2, 0]) / (4.0 * q[0])
    elif i == 2:
        q[1] = 0.5 * np.sqrt(s[2])
        q[3] = (R[2, 0] - R[0, 2]) / (4.0 * q[1])
        q[0] = (R[0, 1] + R[1, 0]) / (4.0 * q[1])
        q[2] = (R[1, 2] + R[2, 1]) / (4.0 * q[1])
    else:
        q[2] = 0.5 * np.sqrt(s[3])
        q[3] = (R[0, 1] - R[1, 0]) / (4.0 * q[2])
        q[0] = (R[0, 2] + R[2, 0]) / (4.0 * q[2])
        q[1] = (R[1, 2] + R[2, 1]) / (4.0 * q[2])
    q /= np.linalg.norm(q)
    # Enforce scalar part >= 0 (quaternion double cover).
    if q[3] < 0.0:
        q = -q
    return q


def quat_multiply(p: np.ndarray, r: np.ndarray) -> np.ndarray:
    """JPL quaternion product: q = p (x) r  <=>  C(q) = C(p) C(r).

    i.e. ``p`` is applied *after* ``r`` in the rotation composition, so the
    error-state update ``q = delta_q (x) q_hat`` corresponds to the local-frame
    rotation error ``delta_theta`` left-multiplying the estimate.
    """
    p = np.asarray(p, dtype=float).reshape(4)
    r = np.asarray(r, dtype=float).reshape(4)
    pv, pw = p[:3], p[3]
    rv, rw = r[:3], r[3]
    qv = pw * rv + rw * pv - np.cross(pv, rv)
    qw = pw * rw - np.dot(pv, rv)
    q = np.empty(4)
    q[:3] = qv
    q[3] = qw
    return q


def quat_inv(q: np.ndarray) -> np.ndarray:
    """JPL quaternion inverse (conjugate for unit quaternion)."""
    q = np.asarray(q, dtype=float).reshape(4)
    qi = np.empty(4)
    qi[:3] = -q[:3]
    qi[3] = q[3]
    return qi


def quat_norm(q: np.ndarray) -> np.ndarray:
    """Normalize a quaternion."""
    q = np.asarray(q, dtype=float).reshape(4)
    return q / np.linalg.norm(q)


def quat_exp(phi: np.ndarray) -> np.ndarray:
    """Exponential map: rotation vector phi (3,) -> JPL quaternion (4,)."""
    phi = np.asarray(phi, dtype=float).reshape(3)
    ang = np.linalg.norm(phi)
    if ang < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = phi / ang
    q = np.empty(4)
    q[:3] = np.sin(ang / 2.0) * axis
    q[3] = np.cos(ang / 2.0)
    return q


def quat_log(q: np.ndarray) -> np.ndarray:
    """Logarithmic map: JPL quaternion -> rotation vector phi (3,).

    Canonicalizes the quaternion double cover (qw >= 0) so the returned
    rotation vector has angle in [0, pi].
    """
    q = np.asarray(q, dtype=float).reshape(4)
    q = quat_norm(q)
    if q[3] < 0.0:
        q = -q
    qv, qw = q[:3], q[3]
    n = np.linalg.norm(qv)
    if n < 1e-12:
        return np.zeros(3)
    ang = 2.0 * np.arctan2(n, qw)
    return ang * qv / n


def quat_error(q: np.ndarray, q_hat: np.ndarray) -> np.ndarray:
    """Local rotation error delta_theta such that q = quat_exp(delta_theta) (x) q_hat."""
    qe = quat_multiply(q, quat_inv(q_hat))
    return quat_log(qe)


def boxplus_quat(q_hat: np.ndarray, dtheta: np.ndarray) -> np.ndarray:
    """Apply error-state update: q = quat_exp(dtheta) (x) q_hat."""
    return quat_norm(quat_multiply(quat_exp(np.asarray(dtheta, dtype=float).reshape(3)), q_hat))


def rot_error(R: np.ndarray, R_hat: np.ndarray) -> np.ndarray:
    """Rotation error vector (3,) for R (true) vs R_hat (estimate), in local frame."""
    return quat_log(quat_multiply(Rot_2_quat(np.asarray(R)), quat_inv(Rot_2_quat(np.asarray(R_hat)))))


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Rotate a global-frame 3-vector into the frame of quaternion q."""
    return quat_2_Rot(q) @ np.asarray(v, dtype=float).reshape(3)


def transform_pose(q_WB: np.ndarray, p_WB: np.ndarray, p_B: np.ndarray) -> np.ndarray:
    """Transform a point p_B (in body {B}) to world {W} given pose (q_WB, p_WB)."""
    R = quat_2_Rot(q_WB)  # maps W -> B
    return R.T @ np.asarray(p_B, dtype=float).reshape(3) + np.asarray(p_WB, dtype=float).reshape(3)
