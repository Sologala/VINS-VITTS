"""Stereo vs monocular comparison bar chart (land scene, 10-seed Monte-Carlo)."""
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

ROWS = [
    ("Stereo S", "results/mc_S.json", C_BLUE),
    ("Mono S", "results/mc_S_mono.json", C_SKY),
    ("Stereo F-seg", "results/mc_Fseg.json", C_GREEN),
    ("Mono F-seg", "results/mc_Fseg_mono.json", C_VERM),
]


def main():
    data = [(n, json.load(open(p)), c) for n, p, c in ROWS if os.path.exists(p)]
    if not data:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    x = np.arange(len(data))
    for key, lab, col_idx in [("rel_rmse", "Relative position", 0), ("imu_pos_rmse", "Robot position", 0)]:
        means = [d[1]["metrics"][key]["mean"] for d in data]
        stds = [d[1]["metrics"][key]["std"] for d in data]
        off = -0.18 if col_idx == 0 else 0.18
        axes[0].bar(x + (off if key == "rel_rmse" else 0.18), means, 0.34,
                    yerr=stds, capsize=3, color=[d[2] for d in data] if key == "rel_rmse" else C_PURPLE,
                    alpha=0.9 if key == "rel_rmse" else 0.6, label=lab)
    axes[0].set_xticks(x); axes[0].set_xticklabels([d[0] for d in data])
    axes[0].set_ylabel("RMSE [m]")
    axes[0].set_title("Stereo vs monocular: position RMSE (10 seeds)")
    axes[0].legend(fontsize=8)
    # orientation bars
    for key, lab, off, col in [("tgt_orient_rmse", "Target orientation", -0.18, C_PURPLE),
                               ("imu_orient_rmse", "Robot orientation", 0.18, C_BLUE)]:
        means = [d[1]["metrics"][key]["mean"] for d in data]
        stds = [d[1]["metrics"][key]["std"] for d in data]
        axes[1].bar(x + off, means, 0.34, yerr=stds, capsize=3, color=col, label=lab)
    axes[1].set_xticks(x); axes[1].set_xticklabels([d[0] for d in data])
    axes[1].set_ylabel("RMSE [deg]")
    axes[1].set_title("Stereo vs monocular: orientation RMSE")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    os.makedirs("results/figures", exist_ok=True)
    fig.savefig("results/figures/mono_compare.png", bbox_inches="tight")
    plt.close(fig)
    print("saved results/figures/mono_compare.png")


if __name__ == "__main__":
    main()
