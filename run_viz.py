"""Generate all figures for the VILTT reproduction report."""
import argparse
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from viltts.sim.dataset import Dataset
from run_est import umeyama

# Okabe-Ito colorblind-safe palette
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_YELLOW = "#F0E442"
C_GREY = "#7F7F7F"

plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "lines.linewidth": 1.8,
})

FIG_DIR = "results/figures"


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)
    return path


def _align_est(ds, est_p):
    R, t, s = umeyama(est_p, ds.frame_p_I.astype(float))
    return (s * R @ est_p.T + t[:, None]).T


def plot_trajectories(ds, est_path="results/est_seed0.npz"):
    d = np.load(est_path)
    gt_pI = ds.frame_p_I.astype(float)
    gt_pT = ds.frame_p_T.astype(float)
    est_pI = d["est_pI"]
    est_pT = d["est_pT"]
    # align using the robot trajectory (same world transform to both)
    R, t, s = umeyama(est_pI, gt_pI)
    est_pI_a = (s * R @ est_pI.T + t[:, None]).T
    est_pT_a = (s * R @ est_pT.T + t[:, None]).T

    fig = plt.figure(figsize=(12, 5.2))
    ax3 = fig.add_subplot(1, 2, 1, projection="3d")
    ax3.plot(gt_pI[:, 0], gt_pI[:, 1], gt_pI[:, 2], color=C_BLUE, label="Tracking robot (GT)")
    ax3.plot(est_pI_a[:, 0], est_pI_a[:, 1], est_pI_a[:, 2], color=C_SKY, ls="--", label="Tracking robot (est)")
    ax3.plot(gt_pT[:, 0], gt_pT[:, 1], gt_pT[:, 2], color=C_GREEN, label="Target (GT)")
    ax3.plot(est_pT_a[:, 0], est_pT_a[:, 1], est_pT_a[:, 2], color=C_VERM, ls="--", label="Target (est)")
    ax3.scatter(*gt_pI[0], color=C_BLUE, marker="s", s=35)
    ax3.scatter(*gt_pT[0], color=C_GREEN, marker="s", s=35)
    ax3.scatter(*gt_pI[-1], color=C_BLUE, marker="D", s=35)
    ax3.scatter(*gt_pT[-1], color=C_GREEN, marker="D", s=35)
    ax3.set_xlabel("x [m]"); ax3.set_ylabel("y [m]"); ax3.set_zlabel("z [m]")
    ax3.set_title("3D trajectories (SE(3)-aligned)")
    ax3.legend(loc="upper left", fontsize=8)
    ax3.view_init(elev=28, azim=-60)

    ax2 = fig.add_subplot(1, 2, 2)
    ax2.plot(gt_pI[:, 0], gt_pI[:, 1], color=C_BLUE, label="Tracking robot (GT)")
    ax2.plot(est_pI_a[:, 0], est_pI_a[:, 1], color=C_SKY, ls="--", label="Tracking robot (est)")
    ax2.plot(gt_pT[:, 0], gt_pT[:, 1], color=C_GREEN, label="Target (GT)")
    ax2.plot(est_pT_a[:, 0], est_pT_a[:, 1], color=C_VERM, ls="--", label="Target (est)")
    ax2.scatter(gt_pI[0,0], gt_pI[0,1], color=C_BLUE, marker="s", s=35)
    ax2.scatter(gt_pT[0,0], gt_pT[0,1], color=C_GREEN, marker="s", s=35)
    ax2.scatter(gt_pI[-1,0], gt_pI[-1,1], color=C_BLUE, marker="D", s=35)
    ax2.scatter(gt_pT[-1,0], gt_pT[-1,1], color=C_GREEN, marker="D", s=35)
    ax2.set_aspect("equal")
    ax2.set_xlabel("x [m]"); ax2.set_ylabel("y [m]")
    ax2.set_title("Top-down view")
    ax2.legend(loc="upper right", fontsize=8)
    fig.suptitle("VILTT reproduction (MuJoCo simulation, seed 0)", y=1.02)
    return _save(fig, "traj_3d_topdown.png")


def plot_errors(ds, est_path="results/est_seed0.npz"):
    d = np.load(est_path)
    t = d["t"]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7.2), sharex=True)
    axes[0].plot(t, d["rel_err"], color=C_VERM, label="||p_rel est - p_rel gt||")
    axes[0].set_ylabel("relative pos error [m]")
    axes[0].set_title("Error over time (seed 0)")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].plot(t, d["tgt_pos_err"], color=C_GREEN, label="target (SE(3)-aligned)")
    axes[1].plot(t, d["imu_pos_err"], color=C_BLUE, label="tracking robot (SE(3)-aligned)")
    axes[1].set_ylabel("position error [m]")
    axes[1].legend(loc="upper right", fontsize=8)

    axes[2].plot(t, d["tgt_orient_curve"], color=C_PURPLE, label="target orientation")
    axes[2].plot(t, d["imu_orient_curve"], color=C_BLUE, label="tracking robot orientation")
    axes[2].set_ylabel("orientation error [deg]")
    axes[2].set_xlabel("time [s]")
    axes[2].legend(loc="upper right", fontsize=8)
    fig.align_ylabels(axes)
    return _save(fig, "errors_over_time.png")


def plot_mc(mc_json="results/mc_results.json", curves_path="results/mc_results_curves.npz"):
    with open(mc_json) as f:
        mc = json.load(f)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    names = ["rel_rmse", "tgt_pos_rmse", "imu_pos_rmse"]
    labels = ["Relative\nposition", "Target\nposition", "Robot\nposition"]
    means = [mc["metrics"][k]["mean"] for k in names]
    stds = [mc["metrics"][k]["std"] for k in names]
    x = np.arange(3)
    axes[0].bar(x, means, yerr=stds, capsize=5, color=[C_VERM, C_GREEN, C_BLUE], alpha=0.9, width=0.55)
    axes[0].set_xticks(x); axes[0].set_xticklabels(labels)
    axes[0].set_ylabel("RMSE [m]")
    axes[0].set_title(f"Monte-Carlo ({mc['n_seeds']} seeds): position RMSE (mean ± std)")
    # reference line: paper Table I Local Velocity (general 3D motion)
    paper = [0.028, 0.318, 0.302]
    for xi, pv in zip(x, paper):
        axes[0].hlines(pv, xi - 0.32, xi + 0.32, colors="black", linestyles=":", linewidth=1.4)
    axes[0].plot([], [], color="black", ls=":", label="paper Table I (Model 2)")
    axes[0].set_ylim(0, max(m + sd for m, sd in zip(means, stds)) * 1.45)
    axes[0].legend(fontsize=8, loc="upper right")
    for xi, m, sd in zip(x, means, stds):
        axes[0].text(xi, m + sd + max(0.02 * max(means), 0.005), f"{m:.3f}", ha="center", fontsize=8)

    names2 = ["tgt_orient_rmse", "imu_orient_rmse"]
    labels2 = ["Target\norientation", "Robot\norientation"]
    means2 = [mc["metrics"][k]["mean"] for k in names2]
    stds2 = [mc["metrics"][k]["std"] for k in names2]
    x2 = np.arange(2)
    axes[1].bar(x2, means2, yerr=stds2, capsize=5, color=[C_PURPLE, C_BLUE], alpha=0.9, width=0.5)
    axes[1].set_xticks(x2); axes[1].set_xticklabels(labels2)
    axes[1].set_ylabel("RMSE [deg]")
    axes[1].set_title("Monte-Carlo: relative orientation RMSE")
    paper2 = [5.625, 2.571]
    for xi, pv in zip(x2, paper2):
        axes[1].hlines(pv, xi - 0.32, xi + 0.32, colors="black", linestyles=":", linewidth=1.4)
    axes[1].plot([], [], color="black", ls=":", label="paper Table I (Model 2)")
    axes[1].set_ylim(0, max(m + sd for m, sd in zip(means2, stds2)) * 1.35)
    axes[1].legend(fontsize=8, loc="upper right")
    for xi, m, sd in zip(x2, means2, stds2):
        axes[1].text(xi, m + sd + max(0.03 * max(means2), 0.1), f"{m:.2f}", ha="center", fontsize=8)
    fig.tight_layout()
    return _save(fig, "mc_summary.png")


def plot_mc_curves(curves_path="results/mc_results_curves.npz"):
    if not os.path.exists(curves_path):
        return None
    z = np.load(curves_path)
    t = np.arange(z["rel_err"].shape[1]) * 0.05
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.4), sharex=True)
    for key, ax, ylabel, title, color in [
        ("rel_err", axes[0], "relative pos error [m]", "Relative position error (all seeds)", C_VERM),
        ("tgt_orient_curve", axes[1], "orientation error [deg]", "Target orientation error (all seeds)", C_PURPLE),
    ]:
        arr = z[key]
        mean = arr.mean(0)
        std = arr.std(0)
        for row in arr:
            ax.plot(t, row, color=color, alpha=0.18, linewidth=1)
        ax.plot(t, mean, color=color, linewidth=2.2, label="mean")
        ax.fill_between(t, mean - std, mean + std, color=color, alpha=0.2, label="±1σ")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=8)
    axes[1].set_xlabel("time [s]")
    fig.tight_layout()
    return _save(fig, "mc_curves.png")


def plot_occlusion(occ_path="results/occlusion_seed0.npz"):
    if not os.path.exists(occ_path):
        return None
    z = np.load(occ_path)
    t = z["full_t"]
    t0, t1 = float(z["t0"]), float(z["t1"])
    fig, axes = plt.subplots(2, 1, figsize=(8.5, 6.2), sharex=True)
    axes[0].axvspan(t0, t1, color=C_GREY, alpha=0.15, label="rep. point occluded")
    axes[0].plot(t, z["full_rel_err"], color=C_GREEN, label="VILTT (rep + target features)")
    axes[0].plot(t, z["rep_only_rel_err"], color=C_VERM, ls="--", label="rep-only (no other target features)")
    axes[0].set_ylabel("relative pos error [m]")
    axes[0].set_title("Representative-point occlusion experiment")
    axes[0].legend(loc="upper right", fontsize=8)

    axes[1].axvspan(t0, t1, color=C_GREY, alpha=0.15)
    axes[1].plot(t, z["full_tgt_orient_curve"], color=C_GREEN)
    axes[1].plot(t, z["rep_only_tgt_orient_curve"], color=C_VERM, ls="--")
    axes[1].set_ylabel("target orientation error [deg]")
    axes[1].set_xlabel("time [s]")
    fig.tight_layout()
    return _save(fig, "occlusion_experiment.png")


def plot_camera_view(ds, frame=50):
    """Synthetic left-camera feature observations (paper Fig. 4 analogue)."""
    fig, ax = plt.subplots(figsize=(7.2, 5.4))
    w = ds.meta.get("width", None)
    W, H = 640, 480
    m_s = ds.obs_static_frame == frame
    m_sl = m_s & (ds.obs_static_cam == 0)
    ax.scatter(ds.obs_static_uv[m_sl, 0], ds.obs_static_uv[m_sl, 1], s=14,
               color=C_GREY, alpha=0.7, label="static features")
    m_t = ds.obs_target_frame == frame
    m_tl = m_t & (ds.obs_target_cam == 0)
    t_feat = ds.obs_target_feat[m_tl]
    uv_t = ds.obs_target_uv[m_tl]
    rep = t_feat == 0
    ax.scatter(uv_t[~rep, 0], uv_t[~rep, 1], s=26, color=C_GREEN, label="target features")
    ax.scatter(uv_t[rep, 0], uv_t[rep, 1], s=70, color=C_YELLOW, edgecolor="k",
               label="representative point")
    ax.invert_yaxis()
    ax.set_xlim(0, W); ax.set_ylim(H, 0)
    ax.set_xlabel("u [px]"); ax.set_ylabel("v [px]")
    ax.set_title(f"Synthetic left-camera observations at t = {ds.frame_t[frame]:.1f} s")
    ax.legend(loc="upper right", fontsize=8)
    return _save(fig, "camera_view_features.png")


def plot_ablation(ab_path="results/ablation_seed0.npz"):
    if not os.path.exists(ab_path):
        return None
    z = np.load(ab_path)
    t = z["full_t"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    for name, label, color, ls in [
        ("full", "VILTT (full)", C_GREEN, "-"),
        ("rep_only", "rep-point only", C_VERM, "--"),
        ("vins_only", "VINS only (target open-loop)", C_GREY, ":"),
    ]:
        axes[0].plot(t, z[f"{name}_rel_err"], color=color, ls=ls, label=label)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("time [s]")
    axes[0].set_ylabel("relative position error [m]")
    axes[0].set_title("Ablation: relative position error (seed 0)")
    axes[0].legend(fontsize=8, loc="upper left")

    names = ["full", "rep_only", "vins_only"]
    labels = ["VILTT", "rep-only", "VINS only"]
    x = np.arange(len(names))
    rel = [float(z[f"{n}_rel_rmse"]) for n in names]
    tgt = [float(z[f"{n}_tgt_pos_rmse"]) for n in names]
    axes[1].bar(x - 0.18, rel, width=0.34, color=C_VERM, label="relative pos RMSE")
    axes[1].bar(x + 0.18, tgt, width=0.34, color=C_GREEN, label="target pos RMSE")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x); axes[1].set_xticklabels(labels)
    axes[1].set_ylabel("RMSE [m]")
    axes[1].set_title("Ablation: RMSE summary")
    axes[1].legend(fontsize=8)
    for xi, (a, b) in enumerate(zip(rel, tgt)):
        axes[1].text(xi - 0.18, a * 1.15, f"{a:.2f}", ha="center", fontsize=7.5)
        axes[1].text(xi + 0.18, b * 1.15, f"{b:.2f}", ha="center", fontsize=7.5)
    fig.tight_layout()
    return _save(fig, "ablation.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/viltts_S.npz")
    args = ap.parse_args()
    ds = Dataset.load(args.data)
    plot_trajectories(ds)
    plot_errors(ds)
    plot_camera_view(ds)
    if os.path.exists("results/mc_S.json"):
        plot_mc("results/mc_S.json", "results/mc_S_curves.npz")
        plot_mc_curves("results/mc_S_curves.npz")
    if os.path.exists("results/occlusion_S.npz"):
        plot_occlusion("results/occlusion_S.npz")
    if os.path.exists("results/ablation_S.npz"):
        plot_ablation("results/ablation_S.npz")


if __name__ == "__main__":
    main()
