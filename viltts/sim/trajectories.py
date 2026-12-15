"""Scripted trajectories for the tracking robot and the moving target.

Positions/orientations are generated analytically on a fine time grid; linear
velocity/acceleration and angular velocity are then recovered by central
differences (robust and simple, accurate on a fine grid).

Conventions:
  * World frame {G}: z-up.
  * q_IG maps {G} -> {I} (IMU/body), via JPL quaternion (see lie.py).
  * The body +z axis is the camera optical axis (camera R_CI = identity).
  * q_TG maps {G} -> {T} (target body), target body origin = representative point.
"""
from __future__ import annotations

import numpy as np

from viltts.lie import quat_2_Rot, quat_error, quat_exp, quat_norm
from viltts.config import Config


def _look_at_quat(pos: np.ndarray, target: np.ndarray) -> np.ndarray:
    """q (world->camera) in the standard CV camera convention:
    camera +z points from `pos` toward `target`, +x is to the right
    (x = z x world_up), +y is down (y = z x x), so image v increases downward."""
    pos = np.asarray(pos, dtype=float)
    target = np.asarray(target, dtype=float)
    zc = target - pos
    n = np.linalg.norm(zc)
    if n < 1e-9:
        return np.array([0.0, 0.0, 0.0, 1.0])
    zc = zc / n
    world_up = np.array([0.0, 0.0, 1.0])
    xc = np.cross(zc, world_up)  # right
    if np.linalg.norm(xc) < 1e-9:
        # looking straight up/down: fall back to x reference
        xc = np.array([1.0, 0.0, 0.0])
    xc = xc / np.linalg.norm(xc)
    yc = np.cross(zc, xc)  # down
    R_WC = np.stack([xc, yc, zc], axis=0)  # maps world -> camera
    from viltts.lie import Rot_2_quat

    return Rot_2_quat(R_WC)


class TrajectorySampler:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.dt = 0.001  # fine sampling for numeric derivatives

    def _path_tangent(self, t):
        """Unnormalised horizontal tangent (vx, vy) of the target path."""
        c = self.cfg.traj
        path = getattr(c, "target_path", "circle")
        tt = np.asarray(t, dtype=float)
        if path == "figure8":
            th = c.figure8_rate * tt
            return c.figure8_a * np.cos(th), c.figure8_b * np.cos(2.0 * th)
        if path == "scurve":
            th = c.scurve_omega * (tt - c.duration / 2.0)
            return np.full_like(tt, c.scurve_speed), c.scurve_amp * c.scurve_omega * np.cos(th)
        ang = c.target_circle_rate * tt
        return -np.sin(ang), np.cos(ang)

    def _robot_pos(self, t: np.ndarray) -> np.ndarray:
        c = self.cfg.traj
        if getattr(c, "robot_mode", "orbit") == "follow":
            tc = self._target_center(t)
            vx, vy = self._path_tangent(t)
            vn = np.hypot(vx, vy) + 1e-12
            x = tc[..., 0] - c.follow_distance * vx / vn
            y = tc[..., 1] - c.follow_distance * vy / vn
            z = c.follow_height + 0.3 * np.sin(c.robot_height_rate * t)
            return np.stack([x, y, z], axis=-1)
        x = c.robot_orbit_radius * np.cos(c.robot_orbit_rate * t)
        y = c.robot_orbit_radius * np.sin(c.robot_orbit_rate * t)
        z = c.robot_height + c.robot_height_amp * np.sin(c.robot_height_rate * t)
        return np.stack([x, y, z], axis=-1)

    def _target_center(self, t: np.ndarray) -> np.ndarray:
        c = self.cfg.traj
        path = getattr(c, "target_path", "circle")
        if path == "figure8":
            th = c.figure8_rate * np.asarray(t, dtype=float)
            x = c.figure8_a * np.sin(th)
            y = c.figure8_b * np.sin(th) * np.cos(th)
            z = np.full_like(x, c.target_planar_height)
            return np.stack([x, y, z], axis=-1)
        if path == "scurve":
            tt = np.asarray(t, dtype=float)
            th = c.scurve_omega * (tt - c.duration / 2.0)
            x = c.scurve_speed * (tt - c.duration / 2.0)
            y = c.scurve_amp * np.sin(th)
            z = np.full_like(x, c.target_planar_height)
            return np.stack([x, y, z], axis=-1)
        x = c.target_circle_radius * np.cos(c.target_circle_rate * t)
        y = c.target_circle_radius * np.sin(c.target_circle_rate * t)
        if c.target_mode == "planar":
            z = np.full_like(x, c.target_planar_height)  # fixed height (box on ground)
        else:
            z = c.target_height + c.target_height_amp * np.sin(c.target_height_rate * t)
        return np.stack([x, y, z], axis=-1)

    def _target_quat(self, t: np.ndarray) -> np.ndarray:
        """q_TG(t): smooth SO(3) trajectory (yaw + small roll/pitch wobble)."""
        c = self.cfg.traj
        if c.target_mode == "planar":
            # Turtlebot-like: yaw only (fixed height)
            if getattr(c, "target_path", "circle") in ("figure8", "scurve"):
                # vehicle heading follows the path tangent
                vx, vy = self._path_tangent(t)
                yaw = np.arctan2(vy, vx)
            else:
                yaw = c.target_yaw_rate * t
            if np.ndim(yaw) == 0:
                return quat_exp(np.array([0.0, 0.0, float(yaw)]))
            return np.array([quat_exp(np.array([0.0, 0.0, yaw_i])) for yaw_i in yaw])
        roll = 0.25 * np.sin(0.3 * t)
        pitch = 0.3 * np.sin(0.5 * t)
        yaw = c.target_yaw_rate * t
        q = np.stack(
            [roll, pitch, yaw], axis=-1
        )  # rotation vector, small-ish angles
        qs = np.array([quat_exp(phi) for phi in q])
        return qs

    def robot_quat(self, t: np.ndarray) -> np.ndarray:
        p = self._robot_pos(t)
        c = self._target_center(t)
        t = np.asarray(t, dtype=float)
        if t.ndim == 0:
            return _look_at_quat(p, c)
        return np.array([_look_at_quat(p[i], c[i]) for i in range(len(p))])

    def robot_pose(self, t: np.ndarray):
        """(p_I, q_IG) evaluated at array of times."""
        return self._robot_pos(t), self.robot_quat(t)

    def target_pose(self, t: np.ndarray):
        """(p_T, q_TG) of the representative point evaluated at array of times."""
        c = self._target_center(t)
        q_TG = self._target_quat(t)
        R_GT = np.array([quat_2_Rot(q).T for q in q_TG])
        p_T = c + np.einsum("nij,j->ni", R_GT, self.cfg.feat.rep_point_offset)
        return p_T, q_TG

    def sample(self) -> dict:
        cfg = self.cfg
        T = cfg.traj.duration
        t = np.arange(0.0, T + self.dt, self.dt)
        n = len(t)

        p_I = self._robot_pos(t)
        tgt_center = self._target_center(t)
        q_IG = np.array([_look_at_quat(p_I[i], tgt_center[i]) for i in range(n)])
        q_TG = self._target_quat(t)

        # representative point (target body origin) global position
        R_GT = np.array([quat_2_Rot(q).T for q in q_TG])  # maps T -> G
        p_T = tgt_center + np.einsum("nij,j->ni", R_GT, cfg.feat.rep_point_offset)

        def central_diff(x: np.ndarray) -> np.ndarray:
            d = np.zeros_like(x)
            d[1:-1] = (x[2:] - x[:-2]) / (2.0 * self.dt)
            d[0] = (x[1] - x[0]) / self.dt
            d[-1] = (x[-1] - x[-2]) / self.dt
            return d

        v_I = central_diff(p_I)
        a_I = central_diff(v_I)
        # Target linear velocity expressed in the target body frame (Model 2:
        # constant local linear velocity; p_dot = R_GT v_T_local).
        v_T_global = central_diff(p_T)
        R_TG = np.array([quat_2_Rot(q) for q in q_TG])  # maps G -> T
        v_T = np.einsum("nij,nj->ni", R_TG, v_T_global)

        # angular velocities in the body frame
        def angvel(q_seq: np.ndarray) -> np.ndarray:
            w = np.zeros((n, 3))
            for i in range(1, n - 1):
                # omega ~ quat_error(q[i+1], q[i-1]) / (2 dt)
                w[i] = quat_error(q_seq[i + 1], q_seq[i - 1]) / (2.0 * self.dt)
            w[0] = quat_error(q_seq[1], q_seq[0]) / self.dt
            w[-1] = quat_error(q_seq[-1], q_seq[-2]) / self.dt
            return w

        w_I = angvel(q_IG)
        w_T = angvel(q_TG)

        return {
            "t": t,
            "p_I": p_I,
            "q_IG": q_IG,
            "v_I": v_I,
            "a_I": a_I,
            "w_I": w_I,
            "p_T": p_T,
            "q_TG": q_TG,
            "v_T": v_T,
            "w_T": w_T,
            "tgt_center": tgt_center,
        }
