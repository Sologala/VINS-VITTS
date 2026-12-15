"""Summarize the frontend experiment results (S / F-seg / F-rembg)."""
import json
import os
import numpy as np

ROWS = [
    ("S", "results/mc_S.json"),
    ("F-seg", "results/mc_Fseg.json"),
    ("F-rembg", "results/mc_Frembg.json"),
]


def main():
    print("| variant | rel_rmse | tgt_pos | imu_pos | tgt_orient | imu_orient |")
    print("|---|---|---|---|---|---|")
    table = {}
    for name, path in ROWS:
        if not os.path.exists(path):
            print(f"| {name} | (missing) |")
            continue
        mc = json.load(open(path))
        m = mc["metrics"]
        row = {k: (v["mean"], v["std"]) for k, v in m.items()}
        table[name] = row
        print(f"| {name} | {row['rel_rmse'][0]:.4f}±{row['rel_rmse'][1]:.3f} | "
              f"{row['tgt_pos_rmse'][0]:.4f}±{row['tgt_pos_rmse'][1]:.3f} | "
              f"{row['imu_pos_rmse'][0]:.4f}±{row['imu_pos_rmse'][1]:.3f} | "
              f"{row['tgt_orient_rmse'][0]:.2f}±{row['tgt_orient_rmse'][1]:.2f} | "
              f"{row['imu_orient_rmse'][0]:.2f}±{row['imu_orient_rmse'][1]:.2f} |")

    print("\n# frontend statistics")
    for name, ds_path in [("F-seg", "data/viltts_Fseg.npz"),
                          ("F-rembg", "data/viltts_Frembg.npz")]:
        if not os.path.exists(ds_path):
            continue
        from viltts.sim.dataset import Dataset
        ds = Dataset.load(ds_path)
        n = len(ds.frame_t)
        print(f"{name}: static obs/frame {len(ds.obs_static_frame)/n:.1f}, "
              f"target obs/frame {len(ds.obs_target_frame)/n:.1f}, "
              f"tracker_stats={ds.meta.get('tracker_stats')}")
        if hasattr(ds, "iou_L") and len(ds.iou_L):
            print(f"  mask IoU (rembg vs MuJoCo GT): L={ds.iou_L.mean():.3f} "
                  f"R={ds.iou_R.mean():.3f} (min {min(ds.iou_L.min(), ds.iou_R.min()):.3f})")


if __name__ == "__main__":
    main()
