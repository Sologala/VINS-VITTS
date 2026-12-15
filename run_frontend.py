"""Run the rendered-feature vision frontend and save an estimator-ready Dataset."""
import argparse

from viltts.config import Config
from viltts.frontend.build_dataset import build_frontend_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["seg", "rembg"], default="seg",
                    help="target mask source: seg (MuJoCo ground-truth segmentation) "
                         "or rembg (u2net salient-object segmentation)")
    ap.add_argument("--out", default=None, help="output npz path")
    ap.add_argument("--scene", choices=["land", "boat", "follow8", "car"], default="land",
                    help="scene preset: land (box + pillars), boat (boat on water, >20 m range) follow8 (figure-8 target, UAV following behind) or car (car on an S-curve, UAV following)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--frames", type=int, default=None, help="limit frame count (debug)")
    ap.add_argument("--mono", action="store_true",
                    help="monocular frontend (left camera only, no stereo KLT/disparity gating)")
    args = ap.parse_args()

    from viltts.scenes import apply_scene
    cfg = Config(seed=args.seed)
    apply_scene(cfg, args.scene)
    if args.scene == "land":
        cfg.traj.target_mode = "planar"
    if args.duration is not None:
        cfg.traj.duration = args.duration

    out = args.out or (f"data/viltts_F{args.mode}.npz" if args.scene == "land"
                       else f"data/viltts_{args.scene}_F{args.mode}.npz")
    if args.mono and args.out is None:
        out = out.replace(".npz", "_mono.npz")
    ds = build_frontend_dataset(cfg, out, mask_mode=args.mode, max_frames=args.frames,
                                mono=args.mono)

    print(ds.summary())
    n = len(ds.frame_t)
    print(f"\nstatic obs/frame ~ {len(ds.obs_static_frame) / n:.1f}, "
          f"target obs/frame ~ {len(ds.obs_target_frame) / n:.1f}")
    print(f"n unique static feats: {len(set(ds.obs_static_feat.tolist()))}, "
          f"n unique target feats: {len(set(ds.obs_target_feat.tolist()))}")
    print("tracker stats:", ds.meta.get("tracker_stats"))
    if args.mode == "rembg":
        print(f"mask IoU (rembg vs MuJoCo GT): mean {ds.iou_L.mean():.3f} (L), "
              f"{ds.iou_R.mean():.3f} (R)")


if __name__ == "__main__":
    main()
