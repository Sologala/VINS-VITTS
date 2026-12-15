"""Figures for the frontend comparison (S / F-seg / F-rembg)."""
import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_GREEN = "#009E73"
C_VERM = "#D55E00"
C_PURPLE = "#CC79A7"
C_GREY = "#7F7F7F"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25,
    "axes.spines.top": False, "axes.spines.right": False,
})

VARIANTS = [
    ("S", "Synthetic features", "results/mc_S.json", C_GREEN),
    ("F-seg", "Frontend + MuJoCo mask", "results/mc_Fseg.json", C_BLUE),
    ("F-rembg", "Frontend + rembg mask", "results/mc_Frembg.json", C_VERM),
]


def load():
    out = {}
    for key, label, path, color in VARIANTS:
        if os.path.exists(path):
            out[key] = json.load(open(path))
    return out


def plot_comparison():
    data = load()
    if not data:
        return None
    names = [v[0] for v in VARIANTS if v[0] in data]
    labels = [v[1] for v in VARIANTS if v[0] in data]
    colors = [v[3] for v in VARIANTS if v[0] in data]
    x = np.arange(len(names))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))
    metrics = [
        ("rel_rmse", "Relative position RMSE [m]"),
        ("tgt_pos_rmse", "Target position RMSE [m]"),
        ("imu_pos_rmse", "Robot position RMSE [m]"),
    ]
    for ax, (key, ylab) in zip(axes, metrics):
        means = [data[n]["metrics"][key]["mean"] for n in names]
        stds = [data[n]["metrics"][key]["std"] for n in names]
        ax.bar(x, means, yerr=stds, capsize=4, color=colors, width=0.55)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12, ha="right", fontsize=8.5)
        ax.set_ylabel(ylab, fontsize=9)
        for xi, m, sd in zip(x, means, stds):
            ax.text(xi, m + sd + 0.02 * max(means), f"{m:.2f}", ha="center", fontsize=8)
    fig.suptitle("Frontend comparison (10-seed Monte-Carlo)", y=1.02)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig("results/figures/frontend_position.png", bbox_inches="tight")
    plt.close(fig)

    # orientation panel
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.0))
    for ax, key, ylab in [
        (axes[0], "tgt_orient_rmse", "Target orientation RMSE [deg]"),
        (axes[1], "imu_orient_rmse", "Robot orientation RMSE [deg]"),
    ]:
        means = [data[n]["metrics"][key]["mean"] for n in names]
        stds = [data[n]["metrics"][key]["std"] for n in names]
        ax.bar(x, means, yerr=stds, capsize=4, color=colors, width=0.55)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=12, ha="right", fontsize=8.5)
        ax.set_ylabel(ylab, fontsize=9)
        for xi, m, sd in zip(x, means, stds):
            ax.text(xi, m + sd + 0.03 * max(means), f"{m:.1f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig("results/figures/frontend_orientation.png", bbox_inches="tight")
    plt.close(fig)
    print("saved frontend comparison figures")


def plot_rembg_iou():
    from viltts.sim.dataset import Dataset
    ds_path = "data/viltts_Frembg.npz"
    if not os.path.exists(ds_path):
        return
    ds = Dataset.load(ds_path)
    t = ds.frame_t
    fig, ax = plt.subplots(figsize=(9, 3.2))
    ax.plot(t, ds.iou_L, color=C_VERM, lw=1.2, label="left camera")
    ax.plot(t, ds.iou_R, color=C_BLUE, lw=1.2, label="right camera")
    ax.set_xlabel("time [s]")
    ax.set_ylabel("mask IoU (rembg vs MuJoCo GT)")
    ax.set_title("rembg segmentation quality over time")
    ax.legend(fontsize=9)
    fig.tight_layout()
    fig.savefig("results/figures/rembg_iou.png", bbox_inches="tight")
    plt.close(fig)
    print("saved rembg IoU figure")


if __name__ == "__main__":
    plot_comparison()
    plot_rembg_iou()
