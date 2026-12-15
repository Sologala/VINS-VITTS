"""Occlusion experiment: representative point hidden for [t0, t1] seconds.

Compares:
  * VILTT (representative point + rigid-body target features)  -- full model
  * rep-only (only the representative point update, no other target features)
showing the paper's key claim: tracking continues when the representative
point is occluded because the other rigid-body features still constrain the
target pose.
"""
import argparse
import json
import numpy as np

from viltts.config import Config
from viltts.sim.dataset import Dataset
from viltts.est.vio import VILTT
from viltts.est.motion_models import Model2
from run_est import compute_metrics


def run_variant(ds, seed, t0, t1, use_target_features=True):
    cfg = Config(seed=seed)
    est = VILTT(
        ds, cfg, model=Model2(), seed=seed,
        rep_occlusion=[(t0, t1)], use_target_features=use_target_features,
    )
    rec = est.run()
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/viltts_S.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--t0", type=float, default=10.0)
    ap.add_argument("--t1", type=float, default=20.0)
    ap.add_argument("--out", default="results/occlusion_seed0.npz")
    args = ap.parse_args()

    ds = Dataset.load(args.data)
    out = {"seed": args.seed, "t0": args.t0, "t1": args.t1}

    for name, use_tf in [("full", True), ("rep_only", False)]:
        rec = run_variant(ds, args.seed, args.t0, args.t1, use_target_features=use_tf)
        m = compute_metrics(ds, rec)
        t = rec["t"]
        mask = (t >= args.t0) & (t <= args.t1)
        print(
            f"{name:8s}: overall rel={m['rel_rmse']:.4f} tgt={m['tgt_pos_rmse']:.4f} "
            f"orient={m['tgt_orient_rmse']:.2f}deg | during occlusion "
            f"rel={np.sqrt((m['rel_err'][mask]**2).mean()):.4f} "
            f"orient={np.sqrt((m['tgt_orient_curve'][mask]**2).mean()):.2f}deg",
            flush=True,
        )
        out[f"{name}_t"] = t
        out[f"{name}_est_pT"] = rec["tgt_p"]
        out[f"{name}_est_pI"] = rec["imu_p"]
        out[f"{name}_rel_err"] = m["rel_err"]
        out[f"{name}_tgt_pos_err"] = m["tgt_pos_err"]
        out[f"{name}_tgt_orient_curve"] = m["tgt_orient_curve"]
        out[f"{name}_rel_rmse"] = m["rel_rmse"]
        out[f"{name}_tgt_pos_rmse"] = m["tgt_pos_rmse"]
        out[f"{name}_tgt_orient_rmse"] = m["tgt_orient_rmse"]

    out["gt_pT"] = ds.frame_p_T.astype(float)
    out["gt_pI"] = ds.frame_p_I.astype(float)
    np.savez(args.out, **out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
