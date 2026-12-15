"""Monte-Carlo evaluation of the VILTT estimator over noise seeds."""
import argparse
import json
import os
import time
import numpy as np

from viltts.config import Config
from viltts.sim.dataset import Dataset
from viltts.est.vio import VILTT
from viltts.est.motion_models import Model2
from run_est import compute_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/viltts_S.npz")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--qvel", type=float, default=None)
    ap.add_argument("--qomega", type=float, default=None)
    ap.add_argument("--out", default="results/mc_results.json")
    ap.add_argument("--save-curves", action="store_true")
    args = ap.parse_args()

    ds = Dataset.load(args.data)
    cfg_template = Config()
    rows = []
    curves = []
    t_start = time.time()
    for seed in range(args.seeds):
        t0 = time.time()
        model = Model2()
        if args.qvel is not None:
            model = Model2(q_vel=args.qvel, q_omega=args.qomega or model.Qc[3, 3])
        est = VILTT(ds, cfg_template, model=model, seed=seed)
        rec = est.run()
        m = compute_metrics(ds, rec)
        row = {
            "seed": seed,
            "rel_rmse": m["rel_rmse"],
            "tgt_pos_rmse": m["tgt_pos_rmse"],
            "imu_pos_rmse": m["imu_pos_rmse"],
            "tgt_orient_rmse": m["tgt_orient_rmse"],
            "imu_orient_rmse": m["imu_orient_rmse"],
            "n_target_feats": int(rec["n_target_feats"]),
            "time_s": time.time() - t0,
        }
        rows.append(row)
        print(
            f"seed {seed:2d}: rel={row['rel_rmse']:.4f} tgt={row['tgt_pos_rmse']:.4f} "
            f"imu={row['imu_pos_rmse']:.4f} tgt_deg={row['tgt_orient_rmse']:.2f} "
            f"imu_deg={row['imu_orient_rmse']:.2f} ({row['time_s']:.0f}s)",
            flush=True,
        )
        if args.save_curves:
            curves.append({
                "rel_err": m["rel_err"], "tgt_pos_err": m["tgt_pos_err"],
                "imu_pos_err": m["imu_pos_err"],
                "tgt_orient_curve": m["tgt_orient_curve"],
                "imu_orient_curve": m["imu_orient_curve"],
            })

    def agg(key):
        v = np.array([r[key] for r in rows])
        return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0, "values": v.tolist()}

    summary = {
        "n_seeds": args.seeds,
        "config": {
            "qvel": args.qvel if args.qvel is not None else Model2().Qc[3, 3],
            "qomega": args.qomega if args.qomega is not None else Model2().Qc[0, 0],
        },
        "metrics": {k: agg(k) for k in ["rel_rmse", "tgt_pos_rmse", "imu_pos_rmse", "tgt_orient_rmse", "imu_orient_rmse"]},
        "total_time_s": time.time() - t_start,
        "rows": rows,
    }
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=2)
    if args.save_curves:
        np.savez(args.out.replace(".json", "_curves.npz"),
                 rel_err=np.array([c["rel_err"] for c in curves]),
                 tgt_pos_err=np.array([c["tgt_pos_err"] for c in curves]),
                 imu_pos_err=np.array([c["imu_pos_err"] for c in curves]),
                 tgt_orient_curve=np.array([c["tgt_orient_curve"] for c in curves]),
                 imu_orient_curve=np.array([c["imu_orient_curve"] for c in curves]))
    print("\n=== Monte-Carlo summary (mean +/- std) ===")
    for k, v in summary["metrics"].items():
        print(f"  {k:18s}: {v['mean']:.4f} +/- {v['std']:.4f}")
    print(f"total time: {summary['total_time_s']:.0f}s")


if __name__ == "__main__":
    main()
