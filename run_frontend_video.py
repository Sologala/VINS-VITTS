"""Render the vision-frontend video.

For each sampled frame the MuJoCo scene is re-rendered through the two mocap
stereo cameras at the exact GT poses (same scene/textures the frontend
dataset was built from), and overlaid with:
  - the tracked FAST/KLT features (static = white, target = green,
    representative point = yellow, with a short trail),
  - the target mask boundary (rembg/u2net mask for F-rembg, MuJoCo
    segmentation mask for F-seg),
  - frame statistics (t, #features, rembg IoU).

Bottom panels: top-down GT vs estimate trajectories (SE(3)-aligned) and the
estimator error curves over time with the current-time marker.

Layout: left cam | right cam / top-down | errors.
"""
import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter
import cv2

from viltts.config import Config
from viltts.sim.dataset import Dataset
from viltts.sim.sensors import camera_pose_from_imu, stereo_extrinsics
from viltts.frontend.scene import MuJoCoScene
from viltts.frontend.masker import MujocoSegMasker, RembgMasker
from run_est import umeyama

C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_YELLOW = "#F0E442"

CACHE_DIR = os.path.join("data", "_tex", "rembg_cache")


def _mask_cache_path(mode, k, cam):
    return os.path.join(CACHE_DIR, f"{mode}_{k:04d}_{cam}.npy")


class CachedRembgMasker:
    """RembgMasker with per-frame cache so re-renders are cheap."""

    def __init__(self):
        os.makedirs(CACHE_DIR, exist_ok=True)
        self._m = RembgMasker()

    def mask(self, rgbL, rgbR, k):
        pL = _mask_cache_path("rembg", k, "L")
        pR = _mask_cache_path("rembg", k, "R")
        if os.path.exists(pL) and os.path.exists(pR):
            return np.load(pL), np.load(pR)
        mL, mR = self._m.mask(rgbL, rgbR)
        np.save(pL, mL)
        np.save(pR, mR)
        return mL, mR


def _draw_features(img, ds, k, cam):
    """Draw tracked features of frame k for camera cam onto an RGB image."""
    m = ds.obs_static_frame == k
    m &= ds.obs_static_cam == cam
    uv = ds.obs_static_uv[m].astype(int)
    for u, v in uv:
        cv2.circle(img, (u, v), 3, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(img, (u, v), 3, (30, 30, 30), 1, cv2.LINE_AA)

    m = ds.obs_target_frame == k
    m &= ds.obs_target_cam == cam
    uv = ds.obs_target_uv[m].astype(int)
    is_rep = ds.obs_target_feat[m] == 0
    for (u, v), rep in zip(uv, is_rep):
        if rep:
            cv2.circle(img, (u, v), 7, (60, 60, 0), -1, cv2.LINE_AA)
            cv2.circle(img, (u, v), 7, (255, 230, 60), 2, cv2.LINE_AA)
        else:
            cv2.circle(img, (u, v), 4, (0, 150, 110), -1, cv2.LINE_AA)
            cv2.circle(img, (u, v), 4, (0, 60, 40), 1, cv2.LINE_AA)
    return img


def _draw_mask_contour(img, mask, color=(0, 220, 220)):
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                               cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img, cnts, -1, color, 2, cv2.LINE_AA)
    return img


def _info_text(img, t, n_s, n_t, iou=None):
    s = f"t = {t:5.2f} s   static = {n_s:3d}   target = {n_t:3d}"
    if iou is not None:
        s += f"   mask IoU = {iou:.2f}"
    cv2.rectangle(img, (0, 0), (img.shape[1] - 1, 26), (20, 20, 20), -1)
    cv2.putText(img, s, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (255, 255, 255), 1, cv2.LINE_AA)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/viltts_Frembg.npz")
    ap.add_argument("--est", default="results/est_Frembg_seed0.npz")
    ap.add_argument("--mask", default="rembg", choices=["seg", "rembg"])
    ap.add_argument("--out", default="results/video/viltts_frontend_Frembg.mp4")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--max-frames", type=int, default=300)
    ap.add_argument("--label", default=None, help="override the variant label in the title")
    args = ap.parse_args()

    cfg = Config()
    ds = Dataset.load(args.data)
    mono = bool(ds.meta.get("mono", False))
    from viltts.scenes import apply_scene
    apply_scene(cfg, ds.meta.get("scene", "land"))
    e = np.load(args.est)
    extL, extR = stereo_extrinsics(cfg)

    scene = MuJoCoScene(cfg)
    if args.mask == "seg":
        masker = MujocoSegMasker(scene)
    else:
        masker = CachedRembgMasker()

    t_f = ds.frame_t.astype(float)
    gt_pI = ds.frame_p_I.astype(float)
    gt_pT = ds.frame_p_T.astype(float)
    gt_center = ds.frame_tgt_center.astype(float)
    est_pI = e["est_pI"].astype(float)
    est_pT = e["est_pT"].astype(float)
    rel_err = e["rel_err"] if "rel_err" in e else \
        np.linalg.norm((est_pT - est_pI) - (gt_pT - gt_pI), axis=1)

    R, t, s = umeyama(est_pI, gt_pI)
    est_pI_a = (s * R @ est_pI.T + t[:, None]).T
    est_pT_a = (s * R @ est_pT.T + t[:, None]).T

    n = len(t_f)
    frame_idx = np.linspace(0, n - 1, min(n, args.max_frames)).round().astype(int)

    plt.rcParams.update({"figure.dpi": 100, "font.size": 9})
    fig = plt.figure(figsize=(12.8, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.62],
                          hspace=0.22, wspace=0.08,
                          left=0.04, right=0.98, top=0.90, bottom=0.05)
    axL = fig.add_subplot(gs[0, 0]); axL.axis("off")
    axR = fig.add_subplot(gs[0, 1]); axR.axis("off")
    axT = fig.add_subplot(gs[1, 0])
    axE = fig.add_subplot(gs[1, 1])

    # top-down trajectories
    axT.plot(gt_pI[:, 0], gt_pI[:, 1], color=C_BLUE, lw=1.3, label="robot GT")
    axT.plot(est_pI_a[:, 0], est_pI_a[:, 1], color=C_SKY, lw=1.3, ls="--", label="robot est")
    axT.plot(gt_pT[:, 0], gt_pT[:, 1], color=C_GREEN, lw=1.3, label="target GT")
    axT.plot(est_pT_a[:, 0], est_pT_a[:, 1], color=C_VERM, lw=1.3, ls="--", label="target est")
    (mk_rg,) = axT.plot([], [], "o", color=C_BLUE, ms=6)
    (mk_re,) = axT.plot([], [], "o", color=C_SKY, ms=6, mec="k", mew=0.5)
    (mk_tg,) = axT.plot([], [], "s", color=C_GREEN, ms=7)
    (mk_te,) = axT.plot([], [], "s", color=C_VERM, ms=7, mec="k", mew=0.5)
    axT.set_aspect("equal")
    axT.set_xlabel("x [m]"); axT.set_ylabel("y [m]")
    axT.set_title("Top-down: GT vs estimate (SE(3)-aligned)", fontsize=10)
    axT.legend(loc="upper right", fontsize=7, ncol=2)

    # error curves
    axE.plot(t_f, rel_err, color=C_VERM, lw=1.4, label="rel. position error [m]")
    axE.plot(t_f, e["tgt_pos_err"], color=C_GREEN, lw=1.4, label="target position error [m]")
    axE.plot(t_f, e["tgt_orient_curve"], color=C_PURPLE, lw=1.4, label="target orientation [deg]")
    axE.set_xlabel("time [s]")
    axE.set_title("Estimator errors (seed 0)", fontsize=10)
    axE.legend(loc="upper right", fontsize=7)
    (cur,) = axE.plot([], [], color="black", lw=1.0)

    variant = "F-rembg (rembg/u2net mask)" if args.mask == "rembg" else "F-seg (MuJoCo mask)"
    if mono:
        variant = "Mono " + variant + ", left camera only"
    if args.label:
        variant = args.label
    fig.suptitle(f"VILTT vision frontend — {variant}, seed 0", fontsize=13, y=0.985)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    writer = FFMpegWriter(fps=args.fps, codec="libx264", bitrate=3000)
    writer.setup(fig, args.out, dpi=100)

    for fi, k in enumerate(frame_idx):
        q_IG, p_I = ds.frame_q_IG[k].astype(float), ds.frame_p_I[k].astype(float)
        box_c, q_TG = gt_center[k], ds.frame_q_TG[k].astype(float)
        q_CL, p_CL = camera_pose_from_imu(q_IG, p_I, extL)
        q_CR, p_CR = camera_pose_from_imu(q_IG, p_I, extR)
        scene.set_poses(box_c, q_TG, p_CL, q_CL, p_CR, q_CR)
        rgbL = scene.render_rgb("camL").copy()
        rgbR = scene.render_rgb("camR").copy()

        if args.mask == "seg":
            mL, mR = masker.mask(rgbL, rgbR)
            iouL = None
        else:
            mL, mR = masker.mask(rgbL, rgbR, k)
            iouL = float(ds.iou_L[k]) if len(ds.iou_L) else None

        mL = _draw_mask_contour(rgbL, mL)
        mR = _draw_mask_contour(rgbR, mR)
        mL = _draw_features(rgbL, ds, k, 0)
        mR = _draw_features(rgbR, ds, k, 1)
        n_sL = int((ds.obs_static_frame == k).sum())
        n_tL = int((ds.obs_target_frame == k).sum())
        mL = _info_text(rgbL, t_f[k], n_sL, n_tL, iouL)
        mR = _info_text(rgbR, t_f[k], n_sL, n_tL, None)

        axL.clear(); axL.axis("off")
        axL.imshow(rgbL)
        axL.set_title("Left camera (tracked features + mask)", fontsize=10)
        axR.clear(); axR.axis("off")
        axR.imshow(rgbR)
        axR.set_title("Right camera (not used: monocular)" if mono else "Right camera", fontsize=10)

        mk_rg.set_data([gt_pI[k, 0]], [gt_pI[k, 1]])
        mk_re.set_data([est_pI_a[k, 0]], [est_pI_a[k, 1]])
        mk_tg.set_data([gt_pT[k, 0]], [gt_pT[k, 1]])
        mk_te.set_data([est_pT_a[k, 0]], [est_pT_a[k, 1]])
        cur.set_data([t_f[k], t_f[k]], axE.get_ylim())
        writer.grab_frame()

        if (fi + 1) % 50 == 0:
            print(f"frame {fi + 1}/{len(frame_idx)}", flush=True)

    writer.finish()
    scene.close()
    plt.close(fig)
    print("saved", args.out)


if __name__ == "__main__":
    main()
