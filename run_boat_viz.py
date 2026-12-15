"""Figures for the boat scenario (4 m boat on water, camera-target range > 20 m)."""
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


def plot_boat_traj(ds, est_path):
    d = np.load(est_path)
    gt_pI = ds.frame_p_I.astype(float)
    gt_pT = ds.frame_p_T.astype(float)
    est_pI, est_pT = d["est_pI"], d["est_pT"]
    R, t, s = umeyama(est_pI, gt_pI)
    est_pI_a = (s * R @ est_pI.T + t[:, None]).T
    est_pT_a = (s * R @ est_pT.T + t[:, None]).T

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, view3d in [(axes[0], True), (axes[1], False)]:
        if view3d:
            ax.remove()
            ax = fig.add_subplot(1, 2, 1, projection="3d")
            axes[0] = ax
            ax.plot(gt_pI[:, 0], gt_pI[:, 1], gt_pI[:, 2], color=C_BLUE, label="tracking robot (GT)")
            ax.plot(est_pI_a[:, 0], est_pI_a[:, 1], est_pI_a[:, 2], color=C_SKY, ls="--", label="tracking robot (est)")
            ax.plot(gt_pT[:, 0], gt_pT[:, 1], gt_pT[:, 2], color=C_GREEN, label="boat (GT)")
            ax.plot(est_pT_a[:, 0], est_pT_a[:, 1], est_pT_a[:, 2], color=C_VERM, ls="--", label="boat (est)")
            ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]"); ax.set_zlabel("z [m]")
            ax.set_title("3D trajectories (SE(3)-aligned)")
            ax.legend(loc="upper left", fontsize=7)
        else:
            ax.plot(gt_pI[:, 0], gt_pI[:, 1], color=C_BLUE, label="tracking robot (GT)")
            ax.plot(est_pI_a[:, 0], est_pI_a[:, 1], color=C_SKY, ls="--", label="tracking robot (est)")
            ax.plot(gt_pT[:, 0], gt_pT[:, 1], color=C_GREEN, label="boat (GT)")
            ax.plot(est_pT_a[:, 0], est_pT_a[:, 1], color=C_VERM, ls="--", label="boat (est)")
            ax.set_aspect("equal")
            ax.set_xlabel("x [m]"); ax.set_ylabel("y [m]")
            ax.set_title("Top-down view")
            ax.legend(loc="upper right", fontsize=7)
    fig.suptitle("Boat scenario (>20 m range): trajectories, seed 0", y=1.02)
    return _save(fig, "boat_traj.png")


def plot_boat_errors(est_path):
    d = np.load(est_path)
    t = d["t"]
    fig, axes = plt.subplots(3, 1, figsize=(8.5, 7.2), sharex=True)
    axes[0].plot(t, d["rel_err"], color=C_VERM)
    axes[0].set_ylabel("relative pos error [m]")
    axes[0].set_title("Boat scenario: error over time (seed 0)")
    axes[1].plot(t, d["tgt_pos_err"], color=C_GREEN, label="boat (SE(3)-aligned)")
    axes[1].plot(t, d["imu_pos_err"], color=C_BLUE, label="tracking robot (SE(3)-aligned)")
    axes[1].set_ylabel("position error [m]")
    axes[1].legend(loc="upper right", fontsize=8)
    axes[2].plot(t, d["tgt_orient_curve"], color=C_PURPLE, label="boat orientation")
    axes[2].plot(t, d["imu_orient_curve"], color=C_BLUE, label="tracking robot orientation")
    axes[2].set_ylabel("orientation error [deg]")
    axes[2].set_xlabel("time [s]")
    axes[2].legend(loc="upper right", fontsize=8)
    fig.align_ylabels(axes)
    return _save(fig, "boat_errors.png")


def plot_boat_mc():
    rows = []
    for name, path in [("S (synthetic)", "results/mc_boat_S.json"),
                       ("F-seg (frontend)", "results/mc_boat_Fseg.json")]:
        if not os.path.exists(path):
            continue
        rows.append((name, json.load(open(path))))
    if not rows:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    x = np.arange(len(rows))
    width = 0.25
    for j, (key, lab, color) in enumerate([
        ("rel_rmse", "Relative position", C_VERM),
        ("tgt_pos_rmse", "Target position", C_GREEN),
        ("imu_pos_rmse", "Robot position", C_BLUE),
    ]):
        means = [r[1]["metrics"][key]["mean"] for r in rows]
        stds = [r[1]["metrics"][key]["std"] for r in rows]
        axes[0].bar(x + (j - 1) * width, means, width, yerr=stds, capsize=3, color=color, label=lab)
    axes[0].set_xticks(x); axes[0].set_xticklabels([r[0] for r in rows])
    axes[0].set_ylabel("RMSE [m]")
    axes[0].set_title("Boat scenario (>20 m): position RMSE (10 seeds)")
    axes[0].legend(fontsize=8)
    for j, (key, lab, color) in enumerate([
        ("tgt_orient_rmse", "Target orientation", C_PURPLE),
        ("imu_orient_rmse", "Robot orientation", C_BLUE),
    ]):
        means = [r[1]["metrics"][key]["mean"] for r in rows]
        stds = [r[1]["metrics"][key]["std"] for r in rows]
        axes[1].bar(x + (j - 0.5) * 0.3, means, 0.3, yerr=stds, capsize=3, color=color, label=lab)
    axes[1].set_xticks(x); axes[1].set_xticklabels([r[0] for r in rows])
    axes[1].set_ylabel("RMSE [deg]")
    axes[1].set_title("Boat scenario: orientation RMSE")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    return _save(fig, "boat_mc.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/viltts_boat_S.npz")
    ap.add_argument("--est", default="results/est_boat_S_seed0.npz")
    args = ap.parse_args()
    ds = Dataset.load(args.data)
    plot_boat_traj(ds, args.est)
    plot_boat_errors(args.est)
    plot_boat_mc()


if __name__ == "__main__":
    main()
