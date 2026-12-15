"""Print Markdown summary tables from the result files (for docs/report.md)."""
import json
import os
import numpy as np


def main():
    print("## Monte-Carlo summary")
    if os.path.exists("results/mc_results.json"):
        with open("results/mc_results.json") as f:
            mc = json.load(f)
        print(f"n_seeds={mc['n_seeds']}  qvel={mc['config']['qvel']}  qomega={mc['config']['qomega']}")
        print("\n| metric | mean | std | values |")
        print("|---|---|---|---|")
        for k, v in mc["metrics"].items():
            vals = ", ".join(f"{x:.3f}" for x in v["values"])
            print(f"| {k} | {v['mean']:.4f} | {v['std']:.4f} | {vals} |")
    else:
        print("(missing results/mc_results.json)")

    print("\n## Occlusion experiment")
    if os.path.exists("results/occlusion_seed0.npz"):
        z = np.load("results/occlusion_seed0.npz")
        t = z["full_t"]
        mask = (t >= float(z["t0"])) & (t <= float(z["t1"]))
        for name in ["full", "rep_only"]:
            print(f"{name:9s} rel_rmse={float(z[name+'_rel_rmse']):.4f} "
                  f"tgt_pos_rmse={float(z[name+'_tgt_pos_rmse']):.4f} "
                  f"orient_rmse={float(z[name+'_tgt_orient_rmse']):.2f} | "
                  f"during occlusion rel={np.sqrt((z[name+'_rel_err'][mask]**2).mean()):.4f} "
                  f"orient={np.sqrt((z[name+'_tgt_orient_curve'][mask]**2).mean()):.2f}")
    else:
        print("(missing results/occlusion_seed0.npz)")

    print("\n## Ablation")
    if os.path.exists("results/ablation_seed0.npz"):
        z = np.load("results/ablation_seed0.npz")
        for name in ["full", "rep_only", "vins_only"]:
            print(f"{name:9s} rel_rmse={float(z[name+'_rel_rmse']):.4f} "
                  f"tgt_pos_rmse={float(z[name+'_tgt_pos_rmse']):.4f} "
                  f"imu_pos_rmse={float(z[name+'_imu_pos_rmse']):.4f} "
                  f"tgt_orient_rmse={float(z[name+'_tgt_orient_rmse']):.2f}")
    else:
        print("(missing results/ablation_seed0.npz)")


if __name__ == "__main__":
    main()
