"""Generate the VILTT simulation dataset (clean measurements + ground truth)."""
from __future__ import annotations

import numpy as np

from viltts.config import Config
from viltts.lie import quat_2_Rot
from viltts.sim.trajectories import TrajectorySampler
from viltts.sim.sensors import camera_intrinsics, stereo_extrinsics, clean_imu, camera_pose_from_imu
from viltts.sim.features import (
    target_features_box_frame,
    static_features,
    project_point,
    ray_box_occluded,
    ray_aabb_occluded,
)
from viltts.sim.scene_layout import pillar_boxes
from viltts.sim.dataset import Dataset

_pillar_boxes = pillar_boxes()


def _interp(x_fine: np.ndarray, t_fine: np.ndarray, t_out: np.ndarray) -> np.ndarray:
    return np.stack([np.interp(t_out, t_fine, x_fine[:, k]) for k in range(x_fine.shape[1])], axis=-1)


def generate(cfg: Config, out_path: str) -> Dataset:
    rng = np.random.default_rng(cfg.seed)
    K = camera_intrinsics(cfg)
    ext_left, ext_right = stereo_extrinsics(cfg)
    samp = TrajectorySampler(cfg)

    # ---- fine-grid trajectory + clean IMU ----
    traj = samp.sample()
    t_fine = traj["t"]
    gyro, acc = clean_imu(traj, cfg)

    # ---- downsample IMU to imu rate ----
    step = max(1, int(round((1.0 / cfg.imu.rate) / samp.dt)))
    imu_idx = np.arange(0, len(t_fine), step)
    imu_t = t_fine[imu_idx]
    imu_gyro = gyro[imu_idx]
    imu_acc = acc[imu_idx]
    imu_q = traj["q_IG"][imu_idx]
    imu_p = traj["p_I"][imu_idx]
    imu_v = traj["v_I"][imu_idx]

    # ---- camera frames ----
    frame_t = np.arange(0.0, cfg.traj.duration, 1.0 / cfg.cam.rate)
    p_I_f, q_IG_f = samp.robot_pose(frame_t)
    p_T_f, q_TG_f = samp.target_pose(frame_t)
    tgt_center_f = samp._target_center(frame_t)
    v_I_f = _interp(traj["v_I"], t_fine, frame_t)
    v_T_f = _interp(traj["v_T"], t_fine, frame_t)
    w_T_f = _interp(traj["w_T"], t_fine, frame_t)

    # ---- features ----
    scene = getattr(cfg, "scene", "land")
    if scene == "boat":
        from viltts.sim import boat_layout as bl

        static_pos = bl.static_features_boat(cfg, rng)
        tgt_surf = bl.target_features_boat(cfg, rng)
        _islet_boxes = bl.islet_boxes()

        def _occluded(origin, X, box_c, q_TG):
            if bl.boat_occluded(origin, X, box_c, q_TG):
                return True
            return any(ray_aabb_occluded(origin, X, c, h) for c, _, h in _islet_boxes)
    elif scene == "car":
        from viltts.sim import car_layout as cl

        static_pos = cl.static_features_car(cfg, rng)
        tgt_surf = cl.target_features_car(cfg, rng)
        _car_pillars = cl.pillar_boxes()

        def _occluded(origin, X, box_c, q_TG):
            if cl.car_occluded(origin, X, box_c, q_TG):
                return True
            return any(ray_aabb_occluded(origin, X, c, h) for c, _, h in _car_pillars)
    else:
        static_pos = static_features(cfg, rng)
        tgt_surf = target_features_box_frame(cfg, rng)

        def _occluded(origin, X, box_c, q_TG):
            if ray_box_occluded(origin, X, box_c, q_TG):
                return True
            return any(ray_aabb_occluded(origin, X, c, h) for c, _, h in _pillar_boxes)

    # target feature 0 is the representative point (body-frame origin)
    target_pos_body = np.vstack([np.zeros(3), tgt_surf - cfg.feat.rep_point_offset])

    # ---- per-frame observations (clean pixel coords) ----
    n_static = len(static_pos)
    n_target = len(target_pos_body)

    obs_s_f, obs_s_c, obs_s_i, obs_s_uv = [], [], [], []
    obs_t_f, obs_t_c, obs_t_i, obs_t_uv = [], [], [], []

    for f in range(len(frame_t)):
        q_IG = q_IG_f[f]
        p_I = p_I_f[f]
        q_TG = q_TG_f[f]
        p_T = p_T_f[f]
        box_c = tgt_center_f[f]
        R_GT = quat_2_Rot(q_TG).T  # target -> world
        tgt_global = p_T + (R_GT @ target_pos_body.T).T

        for cam_idx, extr in enumerate([ext_left, ext_right]):
            q_CG, p_CG = camera_pose_from_imu(q_IG, p_I, extr)
            # static
            for i in range(n_static):
                X = static_pos[i]
                u, v, depth, ok = project_point(X, q_CG, p_CG, K)
                if not ok:
                    continue
                if _occluded(p_CG, X, box_c, q_TG):
                    continue
                if u < 0 or u >= cfg.cam.width or v < 0 or v >= cfg.cam.height:
                    continue
                obs_s_f.append(f); obs_s_c.append(cam_idx); obs_s_i.append(i)
                obs_s_uv.append([u, v])
            # target
            for i in range(n_target):
                X = tgt_global[i]
                u, v, depth, ok = project_point(X, q_CG, p_CG, K)
                if not ok:
                    continue
                if _occluded(p_CG, X, box_c, q_TG):
                    continue
                if u < 0 or u >= cfg.cam.width or v < 0 or v >= cfg.cam.height:
                    continue
                obs_t_f.append(f); obs_t_c.append(cam_idx); obs_t_i.append(i)
                obs_t_uv.append([u, v])

    ds = Dataset(
        meta={
            "seed": cfg.seed,
            "scene": scene,
            "target_init": "multiview" if scene == "boat" else "stereo",
            "gravity_z": float(cfg.gravity[2]),
            "pixel_noise": float(cfg.cam.pixel_noise),
            "gyro_noise": float(cfg.imu.gyro_noise),
            "accel_noise": float(cfg.imu.accel_noise),
            "gyro_rw": float(cfg.imu.gyro_rw),
            "accel_rw": float(cfg.imu.accel_rw),
            "imu_rate": float(cfg.imu.rate),
            "cam_rate": float(cfg.cam.rate),
            "n_static": int(n_static),
            "n_target": int(n_target),
        },
        imu_t=imu_t.astype(np.float32),
        imu_gyro=imu_gyro.astype(np.float32),
        imu_acc=imu_acc.astype(np.float32),
        imu_bias_gyro=cfg.imu.gyro_bias.astype(np.float32),
        imu_bias_acc=cfg.imu.accel_bias.astype(np.float32),
        imu_q=imu_q.astype(np.float32),
        imu_p=imu_p.astype(np.float32),
        imu_v=imu_v.astype(np.float32),
        K=K.astype(np.float32),
        ext_left_q=np.array(ext_left[0], dtype=np.float32),
        ext_left_p=ext_left[1].astype(np.float32),
        ext_right_q=np.array(ext_right[0], dtype=np.float32),
        ext_right_p=ext_right[1].astype(np.float32),
        frame_t=frame_t.astype(np.float32),
        frame_q_IG=q_IG_f.astype(np.float32),
        frame_p_I=p_I_f.astype(np.float32),
        frame_v_I=v_I_f.astype(np.float32),
        frame_q_TG=q_TG_f.astype(np.float32),
        frame_p_T=p_T_f.astype(np.float32),
        frame_v_T=v_T_f.astype(np.float32),
        frame_w_T=w_T_f.astype(np.float32),
        frame_tgt_center=tgt_center_f.astype(np.float32),
        static_pos=static_pos.astype(np.float32),
        target_pos_body=target_pos_body.astype(np.float32),
        rep_point_offset=cfg.feat.rep_point_offset.astype(np.float32),
        obs_static_frame=np.asarray(obs_s_f, dtype=np.int32),
        obs_static_cam=np.asarray(obs_s_c, dtype=np.int8),
        obs_static_feat=np.asarray(obs_s_i, dtype=np.int32),
        obs_static_uv=np.asarray(obs_s_uv, dtype=np.float32),
        obs_target_frame=np.asarray(obs_t_f, dtype=np.int32),
        obs_target_cam=np.asarray(obs_t_c, dtype=np.int8),
        obs_target_feat=np.asarray(obs_t_i, dtype=np.int32),
        obs_target_uv=np.asarray(obs_t_uv, dtype=np.float32),
    )
    ds.save(out_path)
    return ds
