"""Ablation study for the VILTT reproduction (seed 0).

  full       : VILTT = MSCKF static VINS + rep point + in-state target features
  rep_only   : target updates only from the representative point (no other
               target features)
  vins_only  : only static-feature MSCKF; the target state is propagated
               open-loop from its initial estimate (no target measurements)

  no_target  : same as vins_only (target state left as propagated)
"""
import argparse
import numpy as np

from viltts.config import Config
from viltts.sim.dataset import Dataset
from viltts.est.vio import VILTT
from viltts.est.motion_models import Model2
from run_est import compute_metrics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/viltts_S.npz")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="results/ablation_seed0.npz")
    args = ap.parse_args()

    ds = Dataset.load(args.data)
    out = {"seed": args.seed}
    variants = {
        "full": dict(use_target=True, use_target_features=True),
        "rep_only": dict(use_target=True, use_target_features=False),
        "vins_only": dict(use_target=False),
    }
    print(f"VILTT ablation (seed {args.seed}):")
    for name, kw in variants.items():
        cfg = Config(seed=args.seed)
        est = VILTT(ds, cfg, model=Model2(), seed=args.seed, **kw)
        rec = est.run()
        m = compute_metrics(ds, rec)
        print(f"  {name:10s}: rel={m['rel_rmse']:.4f} m  tgt_pos={m['tgt_pos_rmse']:.4f} m  "
              f"imu_pos={m['imu_pos_rmse']:.4f} m  tgt_orient={m['tgt_orient_rmse']:.2f} deg")
        out[f"{name}_rel_err"] = m["rel_err"]
        out[f"{name}_tgt_pos_err"] = m["tgt_pos_err"]
        out[f"{name}_tgt_orient_curve"] = m["tgt_orient_curve"]
        out[f"{name}_rel_rmse"] = m["rel_rmse"]
        out[f"{name}_tgt_pos_rmse"] = m["tgt_pos_rmse"]
        out[f"{name}_imu_pos_rmse"] = m["imu_pos_rmse"]
        out[f"{name}_tgt_orient_rmse"] = m["tgt_orient_rmse"]
        out[f"{name}_t"] = rec["t"]
    np.savez(args.out, **out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
