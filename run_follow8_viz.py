"""Figures for the figure-8 + follow-behind UAV scenario."""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from viltts.sim.dataset import Dataset
from run_est import umeyama

C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"

FIG_DIR = "results/figures"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
    "axes.titlesize": 11, "axes.labelsize": 10, "legend.fontsize": 9,
    "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False, "lines.linewidth": 1.8,
})


def _save(fig, name):
    os.makedirs(FIG_DIR, exist_ok=True)
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    print("saved", path)
    return path


def plot_follow8_traj(ds, est_path):
    d = np.load(est_path)
    gt_pI = ds.frame_p_I.astype(float)
    gt_pT = ds.frame_p_T.astype(float)
    est_pI, est_pT = d["est_pI"], d["est_pT"]
    R, t, s = umeyama(est_pI, gt_pI)
    est_pI_a = (s * R @ est_pI.T + t[:, None]).T
    est_pT_a = (s * R @ est_pT.T + t[:, None]).T

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    ax = axes[0]
    ax.plot(gt_pT[:, 0], gt_pT[:, 1], color=C_GREEN, label="target (GT) — figure-8")
    ax.plot(est_pT_a[:, 0], est_pT_a[:, 1], color=C_VERM, ls="--", label="target (est)")
    ax.plot(gt_pI[:, 0], gt_pI[:, 1], color=C_BLUE, label="UAV (GT) — follows behind")
    ax.plot(est_pI_a[:, 0], est_pI_a[:, 1], color=C_SKY, ls="--", label="UAV (est)")
    for k, mk in [(0, "s"), (len(gt_pT) // 2, "o"), (len(gt_pT) - 1, "D")]:
        ax.scatter(gt_pT[k, 0], gt_pT[k, 1], color=C_GREEN, marker=mk, s=40, zorder=5)
        ax.scatter(gt_pI[k, 0], gt_pI[k, 1], color=C_BLUE, marker=mk, s=40, zorder=5)
    ax.set_aspect("equal")
    ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
    ax.set_title("Trajectories (top-down, GT markers: start/mid/end)")
    ax.legend(loc="upper right", fontsize=8)

    ax2 = axes[1]
    ax2.plot(d["t"], d["rel_err"], color=C_VERM, label="relative position error")
    ax2.plot(d["t"], d["tgt_pos_err"], color=C_GREEN, label="target position error")
    ax2.plot(d["t"], d["imu_pos_err"], color=C_BLUE, label="UAV position error")
    ax2.set_xlabel("time [s]"); ax2.set_ylabel("error [m]")
    ax2.set_title("Error over time (seed 0)")
    ax2.legend(fontsize=8, loc="upper right")
    fig.suptitle("Figure-8 target + following UAV (seed 0)", y=1.02)
    return _save(fig, "follow8_traj.png")


def plot_follow8_errors(est_path):
    d = np.load(est_path)
    t = d["t"]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7.2), sharex=True)
    axes[0].plot(t, d["rel_err"], color=C_VERM)
    axes[0].set_ylabel("relative pos error [m]")
    axes[0].set_title("Figure-8 follow scenario: error over time (seed 0)")
    axes[1].plot(t, d["tgt_pos_err"], color=C_GREEN, label="target (SE(3)-aligned)")
    axes[1].plot(t, d["imu_pos_err"], color=C_BLUE, label="UAV (SE(3)-aligned)")
    axes[1].set_ylabel("position error [m]")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[2].plot(t, d["tgt_orient_curve"], color=C_PURPLE, label="target orientation")
    axes[2].plot(t, d["imu_orient_curve"], color=C_BLUE, label="UAV orientation")
    axes[2].set_ylabel("orientation error [deg]")
    axes[2].set_xlabel("time [s]")
    axes[2].legend(loc="upper right", fontsize=8)
    fig.align_ylabels(axes)
    return _save(fig, "follow8_errors.png")


def plot_follow8_mc():
    rows = []
    for name, path in [("S (synthetic)", "results/mc_follow8_S.json"),
                       ("F-seg (frontend)", "results/mc_follow8_Fseg.json")]:
        if os.path.exists(path):
            rows.append((name, json.load(open(path))))
    if not rows:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(rows))
    width = 0.25
    for j, (key, lab, color) in enumerate([
        ("rel_rmse", "Relative position", C_VERM),
        ("tgt_pos_rmse", "Target position", C_GREEN),
        ("imu_pos_rmse", "UAV position", C_BLUE),
    ]):
        means = [r[1]["metrics"][key]["mean"] for r in rows]
        stds = [r[1]["metrics"][key]["std"] for r in rows]
        axes[0].bar(x + (j - 1) * width, means, width, yerr=stds, capsize=3, color=color, label=lab)
        for xi, m, sd in zip(x + (j - 1) * width, means, stds):
            axes[0].text(xi, m + sd, f"{m:.2f}", ha="center", va="bottom", fontsize=7)
    axes[0].set_xticks(x); axes[0].set_xticklabels([r[0] for r in rows])
    axes[0].set_ylabel("RMSE [m]")
    axes[0].set_title("Figure-8 follow: position RMSE (10 seeds)")
    axes[0].legend(fontsize=8)
    for j, (key, lab, color) in enumerate([
        ("tgt_orient_rmse", "Target orientation", C_PURPLE),
        ("imu_orient_rmse", "UAV orientation", C_BLUE),
    ]):
        means = [r[1]["metrics"][key]["mean"] for r in rows]
        stds = [r[1]["metrics"][key]["std"] for r in rows]
        axes[1].bar(x + (j - 0.5) * 0.3, means, 0.3, yerr=stds, capsize=3, color=color, label=lab)
        for xi, m, sd in zip(x + (j - 0.5) * 0.3, means, stds):
            axes[1].text(xi, m + sd, f"{m:.1f}", ha="center", va="bottom", fontsize=7)
    axes[1].set_xticks(x); axes[1].set_xticklabels([r[0] for r in rows])
    axes[1].set_ylabel("RMSE [deg]")
    axes[1].set_title("Figure-8 follow: orientation RMSE")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, "follow8_mc.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/viltts_follow8_S.npz")
    ap.add_argument("--est", default="results/est_follow8_S_seed0.npz")
    args = ap.parse_args()
    ds = Dataset.load(args.data)
    plot_follow8_traj(ds, args.est)
    plot_follow8_errors(args.est)
    plot_follow8_mc()


if __name__ == "__main__":
    main()
