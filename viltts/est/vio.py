"""VILTT filter: MSCKF + 3D rigid-body target tracking (minimal loop)."""
from __future__ import annotations

import numpy as np

from viltts.lie import quat_2_Rot, quat_exp, quat_multiply, quat_norm, skew
from viltts.config import Config
from viltts.est import state as st
from viltts.est.state import State
from viltts.est.propagator import Propagator
from viltts.est.motion_models import Model2
from viltts.est import updater_static, updater_target
from viltts.est.ekf import ekf_update, iterative_gate, mahalanobis_gate


class VILTT:
    def __init__(self, ds, cfg: Config, model=None, seed=0,
                 window=20, max_track=20, use_target=True, use_static=True,
                 max_target_feats=64, rep_occlusion=None,
                 use_target_features=True, gate_p=0.95):
        self.ds = ds
        self.cfg = cfg
        self.model = model or Model2()
        self.seed = seed
        self.window = window
        self.max_track = max_track
        self.use_target = use_target
        self.use_static = use_static
        self.max_target_feats = max_target_feats
        # intervals [t0, t1] during which the representative point is occluded
        self.rep_occlusion = list(rep_occlusion) if rep_occlusion else []
        # if False, only the representative point is used for target updates
        self.use_target_features = use_target_features
        # Mahalanobis gate confidence for outlier rejection
        self.gate_p = gate_p
        self.K = ds.K
        self.extL = (ds.ext_left_q, ds.ext_left_p)
        self.extR = (ds.ext_right_q, ds.ext_right_p)
        self.gravity = np.array([0.0, 0.0, ds.meta["gravity_z"]])
        self.pixel_noise = ds.meta["pixel_noise"]
        # synthetic pixel noise added per MC seed; datasets whose noise is real
        # (e.g. the rendered-feature frontend) set pixel_noise_sim = 0
        self.pixel_noise_sim = float(ds.meta.get("pixel_noise_sim", ds.meta["pixel_noise"]))

    # ---- noise synthesis ----
    def _noisy_sensors(self):
        rng = np.random.default_rng(self.seed)
        dt = 1.0 / self.ds.meta["imu_rate"]
        imu = self.cfg.imu
        n = len(self.ds.imu_t)
        bg = self.ds.imu_bias_gyro.astype(float).copy()
        ba = self.ds.imu_bias_acc.astype(float).copy()
        gyro_m = np.zeros_like(self.ds.imu_gyro)
        acc_m = np.zeros_like(self.ds.imu_acc)
        for k in range(n):
            bg = bg + imu.gyro_rw * np.sqrt(dt) * rng.standard_normal(3)
            ba = ba + imu.accel_rw * np.sqrt(dt) * rng.standard_normal(3)
            gyro_m[k] = self.ds.imu_gyro[k] + bg + imu.gyro_noise * rng.standard_normal(3)
            acc_m[k] = self.ds.imu_acc[k] + ba + imu.accel_noise * rng.standard_normal(3)
        uv_s = self.ds.obs_static_uv + self.pixel_noise_sim * rng.standard_normal(self.ds.obs_static_uv.shape)
        uv_t = self.ds.obs_target_uv + self.pixel_noise_sim * rng.standard_normal(self.ds.obs_target_uv.shape)
        return gyro_m, acc_m, uv_s, uv_t

    @staticmethod
    def _group_by_frame(frames, cams, feats, uv, n_frames):
        out = [[] for _ in range(n_frames)]
        for i in range(len(frames)):
            out[frames[i]].append((cams[i], feats[i], uv[i]))
        return out

    # ---- initialization ----
    def _init_state(self, rng):
        ds = self.ds
        s = State()
        # IMU init near ground truth with uncertainty
        gt_q = ds.imu_q[0]
        gt_p = ds.imu_p[0]
        gt_v = ds.imu_v[0]
        dtheta = 0.01 * rng.standard_normal(3)
        s.q_IG = quat_norm(quat_multiply(quat_exp(dtheta), gt_q))
        s.p_I = gt_p + 0.05 * rng.standard_normal(3)
        s.v_I = gt_v + 0.05 * rng.standard_normal(3)
        s.b_gyro = np.zeros(3)
        s.b_acc = np.zeros(3)

        P0 = np.eye(15)
        P0[0:3, 0:3] = np.eye(3) * (0.02) ** 2
        P0[3:6, 3:6] = np.eye(3) * (0.02) ** 2
        P0[6:9, 6:9] = np.eye(3) * (0.2) ** 2
        P0[9:12, 9:12] = np.eye(3) * (0.05) ** 2
        P0[12:15, 12:15] = np.eye(3) * (0.1) ** 2
        s.P = P0

        # target init
        gt_qT = ds.frame_q_TG[0]
        gt_pT = ds.frame_p_T[0]
        gt_vT = ds.frame_v_T[0]
        gt_wT = ds.frame_w_T[0]
        dtheta_t = 0.03 * rng.standard_normal(3)
        s.q_TG = quat_norm(quat_multiply(quat_exp(dtheta_t), gt_qT))
        s.p_T = gt_pT + 0.1 * rng.standard_normal(3)
        s.v_T = gt_vT + 0.1 * rng.standard_normal(3)
        s.omega_T = gt_wT + 0.02 * rng.standard_normal(3)
        s.target_initialized = True

        n = s.dim  # 15 + 12
        P = np.zeros((n, n))
        P[:15, :15] = P0
        P[15:18, 15:18] = np.eye(3) * (0.05) ** 2
        P[18:21, 18:21] = np.eye(3) * (0.05) ** 2
        P[21:24, 21:24] = np.eye(3) * (0.2) ** 2
        P[24:27, 24:27] = np.eye(3) * (0.2) ** 2
        s.P = P
        return s

    def _stereo_triangulate(self, p_I, q_IG, uvL, uvR):
        K = self.K
        A, b = [], []
        for extr, uv in [(self.extL, uvL), (self.extR, uvR)]:
            R_CI = quat_2_Rot(extr[0])
            R_IG = quat_2_Rot(q_IG)
            R_CG = R_CI @ R_IG
            p_CG = p_I + R_IG.T @ extr[1]
            fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
            br = np.array([(uv[0] - cx) / fx, (uv[1] - cy) / fy, 1.0])
            bx = skew(br)
            A.append(bx @ R_CG)
            b.append(bx @ R_CG @ p_CG)
        X, *_ = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)
        return X

    # ---- main run ----
    def run(self):
        ds = self.ds
        cfg = self.cfg
        rng = np.random.default_rng(self.seed)
        gyro_m, acc_m, uv_s, uv_t = self._noisy_sensors()

        n_frames = len(ds.frame_t)

        # group observations
        obs_s = self._group_by_frame(ds.obs_static_frame, ds.obs_static_cam, ds.obs_static_feat, uv_s, n_frames)
        obs_t = self._group_by_frame(ds.obs_target_frame, ds.obs_target_cam, ds.obs_target_feat, uv_t, n_frames)

        s = self._init_state(rng)
        prop = Propagator(cfg, self.model, self.gravity)

        # running IMU pointer
        imu_idx = 0

        # feature tracking
        tracks = {}  # feat_id -> list of (clone_idx, cam_idx, uv)
        feat_to_idx = {}  # dataset feat id -> state feature index
        rep_rej = 0  # consecutive rejected rep updates

        # records
        rec = {
            "t": [], "imu_q": [], "imu_p": [], "imu_v": [],
            "tgt_q": [], "tgt_p": [], "tgt_v": [], "tgt_w": [],
        }

        for k in range(n_frames):
            t_k = ds.frame_t[k]

            # ---- propagate IMU to t_k ----
            dt_imu = 1.0 / ds.meta["imu_rate"]
            while imu_idx < len(ds.imu_t) and ds.imu_t[imu_idx] < t_k - 1e-9:
                prop.propagate_step(s, gyro_m[imu_idx], acc_m[imu_idx], dt_imu)
                imu_idx += 1

            # ---- trim the clone window BEFORE adding the new clone ----
            # (keeps clone indices in [0, window-1]; observations recorded this
            # frame then always point at the freshly added clone)
            while len(s.clones) >= self.window:
                s.drop_oldest_clone()
                for feat in list(tracks.keys()):
                    new_track = []
                    for (ci, cam, uv) in tracks[feat]:
                        if ci > 0:
                            new_track.append((ci - 1, cam, uv))
                    tracks[feat] = new_track
                    if not tracks[feat]:
                        del tracks[feat]

            # ---- clone ----
            s.add_clone(t_k, s.q_IG.copy(), s.p_I.copy())
            clone_k = len(s.clones) - 1

            # ---- static feature tracking ----
            seen = set()
            for (cam, feat, uv) in obs_s[k]:
                seen.add(feat)
                if feat not in tracks:
                    tracks[feat] = []
                tracks[feat].append((clone_k, cam, uv))
            # finalize lost features (per-feature updates)
            if self.use_static:
                for feat in list(tracks.keys()):
                    if feat not in seen or len(tracks[feat]) >= self.max_track:
                        res = updater_static.feature_residual(
                            s, tracks[feat], self.K, self.pixel_noise,
                            self.extL, self.extR, gate_p=self.gate_p
                        )
                        if res is not None:
                            r, H = res
                            R = self.pixel_noise**2 * np.eye(len(r))
                            ekf_update(s, r, H, R)
                        del tracks[feat]

            # ---- target updates ----
            if self.use_target:
                rep_occluded = any(t0 <= t_k <= t1 for (t0, t1) in self.rep_occlusion)
                rep_obs = [] if rep_occluded else [
                    (clone_k, cam, uv) for (cam, feat, uv) in obs_t[k] if feat == 0
                ]

                # target features in state: collect obs
                feat_obs = {}
                if self.use_target_features:
                    for (cam, feat, uv) in obs_t[k]:
                        if feat == 0:
                            continue
                        feat_obs.setdefault(feat, []).append((clone_k, cam, uv))

                    # add new target features (stereo init)
                    for feat in feat_obs:
                        if len(s.target_feats) >= self.max_target_feats:
                            break
                        if feat not in feat_to_idx and len(feat_obs[feat]) >= 2:
                            obs_lr = feat_obs[feat][:2]
                            if obs_lr[0][1] != obs_lr[1][1]:  # one left one right
                                uvL = obs_lr[0][2] if obs_lr[0][1] == 0 else obs_lr[1][2]
                                uvR = obs_lr[1][2] if obs_lr[1][1] == 1 else obs_lr[0][2]
                                X_G = self._stereo_triangulate(s.p_I, s.q_IG, uvL, uvR)
                                pf_t = quat_2_Rot(s.q_TG) @ (X_G - s.p_T)
                                s.add_target_feat(pf_t)
                                feat_to_idx[feat] = len(s.target_feats) - 1

                # rep point update (gated; re-anchor after 3 consecutive
                # HARD rejections — absorbs rep switches / KLT losses).
                # Marginal rejections (the 0.90 gate rejects ~10% of frames on
                # pure pixel noise) must not count towards re-anchoring:
                # otherwise 3 noise draws in a row (~0.1%/frame) trigger a
                # spurious reset of p_T to a noisy single-pair stereo
                # triangulation (depth std ~2.8 m at 10 m, 0.1 m baseline).
                res = updater_target.rep_point_residual(s, rep_obs, self.K, self.extL, self.extR)
                if res is not None:
                    r, H = res
                    R = self.pixel_noise**2 * np.eye(len(r))
                    gated = iterative_gate(r, H, s.P, R, min(self.gate_p, 0.90))
                    if gated is not None:
                        rep_rej = 0
                        ekf_update(s, *gated)
                    elif len(rep_obs) >= 2:
                        _, _, ok_hard = mahalanobis_gate(r, H, s.P, R, 0.999)
                        if not ok_hard:
                            rep_rej += 1
                    else:
                        rep_rej = 0
                    if rep_rej >= 3 and len(rep_obs) >= 2:
                        obs_lr = rep_obs[:2]
                        if obs_lr[0][1] != obs_lr[1][1]:
                            uvL = obs_lr[0][2] if obs_lr[0][1] == 0 else obs_lr[1][2]
                            uvR = obs_lr[1][2] if obs_lr[1][1] == 1 else obs_lr[0][2]
                            X_G = self._stereo_triangulate(s.p_I, s.q_IG, uvL, uvR)
                            s.p_T = X_G
                            ti = s.target_idx()
                            s.P[ti.start + 6:ti.start + 9, :] = 0.0
                            s.P[:, ti.start + 6:ti.start + 9] = 0.0
                            s.P[ti.start + 6:ti.start + 9, ti.start + 6:ti.start + 9] = (0.5 ** 2) * np.eye(3)
                            rep_rej = 0

                # target feature updates (per-feature, gated; the frontend's
                # small-box features are noisier, so the gate and R are looser)
                tf_noise = max(self.pixel_noise, 2.0)
                for feat in list(feat_to_idx.keys()):
                    if feat in feat_obs:
                        res = updater_target.target_feature_residual(
                            s, feat_to_idx[feat], feat_obs[feat], self.K, self.extL, self.extR
                        )
                        if res is not None:
                            r, H = res
                            R = tf_noise**2 * np.eye(len(r))
                            gated = iterative_gate(r, H, s.P, R, min(self.gate_p, 0.75))
                            if gated is not None:
                                ekf_update(s, *gated)

            # ---- record ----
            rec["t"].append(t_k)
            rec["imu_q"].append(s.q_IG.copy())
            rec["imu_p"].append(s.p_I.copy())
            rec["imu_v"].append(s.v_I.copy())
            rec["tgt_q"].append(s.q_TG.copy())
            rec["tgt_p"].append(s.p_T.copy())
            rec["tgt_v"].append(s.v_T.copy())
            rec["tgt_w"].append(s.omega_T.copy())

        for key in rec:
            rec[key] = np.asarray(rec[key])
        rec["n_target_feats"] = len(feat_to_idx)
        return rec
