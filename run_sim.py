"""Generate the VILTT simulation dataset."""
import argparse
import numpy as np

from viltts.config import Config
from viltts.sim.generate import generate
from viltts.sim.dataset import Dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="output npz path (default: data/viltts_<mode>.npz)")
    ap.add_argument("--mode", choices=["3d", "planar"], default="3d",
                    help="target motion mode: 3d (UAV-like) or planar (Turtlebot-like)")
    ap.add_argument("--scene", choices=["land", "boat", "follow8", "car"], default="land",
                    help="scene preset: land (box + pillars), boat (boat on water, >20 m range) follow8 (figure-8 target, UAV following behind) or car (car on an S-curve, UAV following)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=None)
    args = ap.parse_args()

    from viltts.scenes import apply_scene
    cfg = Config(seed=args.seed)
    apply_scene(cfg, args.scene)
    if args.mode != "3d" or args.scene == "land":
        cfg.traj.target_mode = args.mode
    if args.duration is not None:
        cfg.traj.duration = args.duration

    out = args.out or f"data/viltts_{args.mode}.npz"
    ds = generate(cfg, out)
    print(ds.summary())

    # sanity: visibility statistics
    n_frames = len(ds.frame_t)
    s_per = len(ds.obs_static_frame) / n_frames
    t_per = len(ds.obs_target_frame) / n_frames
    frames_with_target = len(np.unique(ds.obs_target_frame))
    rep_obs = int(np.sum(ds.obs_target_feat == 0))
    print(f"\nstatic obs/frame ~ {s_per:.1f}, target obs/frame ~ {t_per:.1f}")
    print(f"target visible in {frames_with_target}/{n_frames} frames")
    print(f"representative point observed {rep_obs} times")


if __name__ == "__main__":
    main()
