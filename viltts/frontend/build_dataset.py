"""Run the rendered-feature frontend and assemble an estimator-ready Dataset.

Pipeline: MuJoCo stereo rendering -> target mask (MuJoCo segmentation or rembg)
-> FAST/KLT/RANSAC feature frontend -> representative-point selection ->
Dataset (obs_static_*/obs_target_* + ground truth re-anchored to the chosen
representative point).

Output meta: pixel_noise = measurement sigma used by the estimator;
pixel_noise_sim = 0 (the frontend noise is real, no synthetic noise per seed).
"""
from __future__ import annotations

import numpy as np
import cv2

from viltts.config import Config
from viltts.sim.dataset import Dataset
from viltts.sim.trajectories import TrajectorySampler
from viltts.sim.sensors import camera_intrinsics, stereo_extrinsics, clean_imu, camera_pose_from_imu
from viltts.sim.features import ray_box_entry
from viltts.lie import quat_2_Rot
from viltts.frontend.scene import MuJoCoScene
from viltts.frontend.masker import MujocoSegMasker, RembgMasker
from viltts.frontend.tracker import FeatureTracker

BOX_HALF = 0.5
PIXEL_NOISE_MEAS = 1.0  # measurement sigma for the estimator (KLT noise is heavy-tailed)


def _interp(x_fine, t_fine, t_out):
    return np.stack([np.interp(t_out, t_fine, x_fine[:, k]) for k in range(x_fine.shape[1])], axis=-1)


def build_frontend_dataset(cfg: Config, out_path: str, mask_mode="seg",
                           max_frames=None, progress_every=50, mono=False):
    K = camera_intrinsics(cfg)
    extL, extR = stereo_extrinsics(cfg)
    samp = TrajectorySampler(cfg)
    traj = samp.sample()
    t_fine = traj["t"]
    gyro, acc = clean_imu(traj, cfg)

    # IMU arrays at the configured rate
    step = max(1, int(round((1.0 / cfg.imu.rate) / samp.dt)))
    imu_idx = np.arange(0, len(t_fine), step)

    frame_t = np.arange(0.0, cfg.traj.duration, 1.0 / cfg.cam.rate)
    if max_frames is not None:
        frame_t = frame_t[:max_frames]
    n_frames = len(frame_t)

    p_I_f, q_IG_f = samp.robot_pose(frame_t)
    _, q_TG_f = samp.target_pose(frame_t)
    box_center_f = samp._target_center(frame_t)
    v_I_f = _interp(traj["v_I"], t_fine, frame_t)
    w_T_f = _interp(traj["w_T"], t_fine, frame_t)

    scene_type = getattr(cfg, "scene", "land")
    scene = MuJoCoScene(cfg)
    masker = MujocoSegMasker(scene) if mask_mode == "seg" else RembgMasker()
    # boat scene is tracked from >20 m: stereo disparity is ~2-3 px there, so
    # the default 4 px disparity gate (tuned for 3-18 m) would reject everything
    min_disp = 1.0 if scene_type == "boat" else 4.0
    tracker = FeatureTracker(W=cfg.cam.width, H=cfg.cam.height, min_disp=min_disp, mono=mono)

    # raw per-frame records: list of (obs_dict, p_CL, q_CL, maskL, maskR)
    raw = []
    iou_L, iou_R = [], []
    for k in range(n_frames):
        q_IG, p_I = q_IG_f[k], p_I_f[k]
        box_c, q_TG = box_center_f[k], q_TG_f[k]
        q_CL, p_CL = camera_pose_from_imu(q_IG, p_I, extL)
        q_CR, p_CR = camera_pose_from_imu(q_IG, p_I, extR)
        scene.set_poses(box_c, q_TG, p_CL, q_CL, p_CR, q_CR)
        rgbL = scene.render_rgb("camL")
        rgbR = scene.render_rgb("camR")
        maskL, maskR = masker.mask(rgbL, rgbR)
        if mask_mode == "rembg":
            # IoU of the rembg mask against the MuJoCo ground-truth mask
            gtL, gtR = scene.target_mask("camL"), scene.target_mask("camR")
            iou_L.append(_iou(maskL, gtL))
            iou_R.append(_iou(maskR, gtR))
        grayL = cv2.cvtColor(rgbL, cv2.COLOR_RGB2GRAY)
        grayR = None if mono else cv2.cvtColor(rgbR, cv2.COLOR_RGB2GRAY)
        obs = tracker.step(grayL, grayR, maskL)
        raw.append((obs, p_CL, q_CL))
        if (k + 1) % progress_every == 0:
            print(f"frame {k + 1}/{n_frames}  active={len(obs)}  "
                  f"target={tracker.stats['n_target']}", flush=True)

    # ---- segmented representative point ----
    # The rep is re-selected every `seg_len` frames from the feature closest to
    # the mask centroid. This bounds the KLT template-drift on the small box
    # (a single rep tracked for 30 s slides ~0.7 m along the surface), and the
    # estimator needs no changes: feat 0 simply points to different box
    # features in different segments, with the GT re-anchored accordingly.
    seen_frames = {}
    for k, (obs, _, _) in enumerate(raw):
        for tid, o in obs.items():
            if o["cls"] == 1:
                seen_frames.setdefault(tid, []).append(k)

    seg_len = 15
    n_segs = (n_frames + seg_len - 1) // seg_len
    seg_rep = {}
    for sg in range(n_segs):
        k0 = sg * seg_len
        if k0 >= n_frames:
            break
        k1 = min(k0 + seg_len, n_frames)
        seg_cands = [tid for tid, fs in seen_frames.items()
                     if sum(k0 <= f < k1 for f in fs) >= 8]
        obs0, p_CL, q_CL = raw[k0]
        q_CRk, p_CRk = camera_pose_from_imu(q_IG_f[k0], p_I_f[k0], extR)
        scene.set_poses(box_center_f[k0], q_TG_f[k0], p_CL, q_CL, p_CRk, q_CRk)
        maskL, _ = masker.mask(scene.render_rgb("camL"), scene.render_rgb("camR"))
        ys, xs = np.nonzero(maskL)
        if len(xs) == 0:
            continue
        cxy = np.array([xs.mean(), ys.mean()])
        pos0 = {}
        for tid in seg_cands:
            o = raw[k0][0].get(tid)
            if o is not None and o["cls"] == 1:
                pos0[tid] = o["L"]
        if not pos0:
            continue
        cands_sorted = sorted(pos0, key=lambda tid: np.linalg.norm(np.array(pos0[tid]) - cxy))
        for tid in cands_sorted:
            u, v = pos0[tid]
            d_cam = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0])
            R_CG = quat_2_Rot(q_CL)
            d_world = R_CG.T @ d_cam
            if scene_type == "boat":
                from viltts.sim.boat_layout import boat_ray_entry
                t_entry = boat_ray_entry(p_CL, d_world, box_center_f[k0], q_TG_f[k0])
            elif scene_type == "car":
                from viltts.sim.car_layout import car_ray_entry
                t_entry = car_ray_entry(p_CL, d_world, box_center_f[k0], q_TG_f[k0])
            else:
                t_entry = ray_box_entry(p_CL, d_world, box_center_f[k0], q_TG_f[k0], BOX_HALF)
            if t_entry is None or t_entry <= 0:
                continue
            X_G = p_CL + t_entry * d_world
            rep_local = quat_2_Rot(q_TG_f[k0]) @ (X_G - box_center_f[k0])
            seg_rep[sg] = {"tid": tid, "rep_local": rep_local, "k0": k0}
            break
    assert seg_rep, "no representative point found"
    scene.close()
    print(f"segmented rep: {len(seg_rep)}/{n_segs} segments (seg_len={seg_len})", flush=True)
    # frame -> segment index (missing segments fall back to the previous rep)
    seg_of = []
    for k in range(n_frames):
        s = k // seg_len
        while s not in seg_rep and s > 0:
            s -= 1
        seg_of.append(s)

    # ---- assemble observations with id remapping (target: rep -> 0) ----
    obs_s_f, obs_s_c, obs_s_i, obs_s_uv = [], [], [], []
    obs_t_f, obs_t_c, obs_t_i, obs_t_uv = [], [], [], []
    tgt_id_map = {}
    next_tgt_id = 1
    for k, (obs, _, _) in enumerate(raw):
        rep_tid = seg_rep[seg_of[k]]["tid"]
        for tid, o in obs.items():
            if o["cls"] == 1:
                if tid == rep_tid:
                    remap = 0
                else:
                    remap = tgt_id_map.setdefault(tid, next_tgt_id)
                    if remap == next_tgt_id:
                        next_tgt_id += 1
                obs_t_f.append(k); obs_t_c.append(0); obs_t_i.append(remap)
                obs_t_uv.append([o["L"][0], o["L"][1]])
                if not mono:
                    obs_t_f.append(k); obs_t_c.append(1); obs_t_i.append(remap)
                    obs_t_uv.append([o["R"][0], o["R"][1]])
            else:
                obs_s_f.append(k); obs_s_c.append(0); obs_s_i.append(tid)
                obs_s_uv.append([o["L"][0], o["L"][1]])
                if not mono:
                    obs_s_f.append(k); obs_s_c.append(1); obs_s_i.append(tid)
                    obs_s_uv.append([o["R"][0], o["R"][1]])

    # ---- ground truth re-anchored to the (segmented) representative point ----
    R_box_f = np.array([quat_2_Rot(q).T for q in q_TG_f])  # maps T -> G
    p_T_f = np.zeros_like(box_center_f)
    for k in range(n_frames):
        p_T_f[k] = box_center_f[k] + R_box_f[k] @ seg_rep[seg_of[k]]["rep_local"]
    v_T_global = np.gradient(p_T_f, frame_t, axis=0)
    R_TG_f = np.array([quat_2_Rot(q) for q in q_TG_f])
    v_T_f = np.einsum("nij,nj->ni", R_TG_f, v_T_global)
    rep_locals = np.array([seg_rep[s]["rep_local"] for s in sorted(seg_rep)])

    ds = Dataset(
        meta={
            "seed": cfg.seed,
            "gravity_z": float(cfg.gravity[2]),
            "pixel_noise": PIXEL_NOISE_MEAS,
            "pixel_noise_sim": 0.0,
            "gyro_noise": float(cfg.imu.gyro_noise),
            "accel_noise": float(cfg.imu.accel_noise),
            "gyro_rw": float(cfg.imu.gyro_rw),
            "accel_rw": float(cfg.imu.accel_rw),
            "imu_rate": float(cfg.imu.rate),
            "cam_rate": float(cfg.cam.rate),
            "mask_mode": mask_mode,
            "scene": scene_type,
            "mono": bool(mono),
            "target_init": "multiview" if (scene_type == "boat" or mono) else "stereo",
            "rep_seg_len": int(seg_len),
            "tracker_stats": {k: int(v) for k, v in tracker.stats.items()},
        },
        imu_t=t_fine[imu_idx].astype(np.float32),
        imu_gyro=gyro[imu_idx].astype(np.float32),
        imu_acc=acc[imu_idx].astype(np.float32),
        imu_bias_gyro=cfg.imu.gyro_bias.astype(np.float32),
        imu_bias_acc=cfg.imu.accel_bias.astype(np.float32),
        imu_q=traj["q_IG"][imu_idx].astype(np.float32),
        imu_p=traj["p_I"][imu_idx].astype(np.float32),
        imu_v=traj["v_I"][imu_idx].astype(np.float32),
        K=K.astype(np.float32),
        ext_left_q=np.array(extL[0], dtype=np.float32),
        ext_left_p=extL[1].astype(np.float32),
        ext_right_q=np.array(extR[0], dtype=np.float32),
        ext_right_p=extR[1].astype(np.float32),
        frame_t=frame_t.astype(np.float32),
        frame_q_IG=q_IG_f.astype(np.float32),
        frame_p_I=p_I_f.astype(np.float32),
        frame_v_I=v_I_f.astype(np.float32),
        frame_q_TG=q_TG_f.astype(np.float32),
        frame_p_T=p_T_f.astype(np.float32),
        frame_v_T=v_T_f.astype(np.float32),
        frame_w_T=w_T_f.astype(np.float32),
        frame_tgt_center=box_center_f.astype(np.float32),
        rep_local=rep_locals.astype(np.float32),
        obs_static_frame=np.asarray(obs_s_f, dtype=np.int32),
        obs_static_cam=np.asarray(obs_s_c, dtype=np.int8),
        obs_static_feat=np.asarray(obs_s_i, dtype=np.int32),
        obs_static_uv=np.asarray(obs_s_uv, dtype=np.float32),
        obs_target_frame=np.asarray(obs_t_f, dtype=np.int32),
        obs_target_cam=np.asarray(obs_t_c, dtype=np.int8),
        obs_target_feat=np.asarray(obs_t_i, dtype=np.int32),
        obs_target_uv=np.asarray(obs_t_uv, dtype=np.float32),
        iou_L=np.asarray(iou_L, dtype=np.float32),
        iou_R=np.asarray(iou_R, dtype=np.float32),
    )
    ds.save(out_path)
    return ds


def _iou(a, b):
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter / union) if union else 0.0
