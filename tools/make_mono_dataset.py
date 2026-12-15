"""Convert a stereo dataset to a monocular (left-camera-only) dataset.

usage: make_mono_dataset.py <src.npz> <dst.npz>

Drops all right-camera observations and enables multi-view target-feature
initialisation (single-frame stereo init is unavailable without the right view).
"""
import sys

from viltts.sim.dataset import Dataset


def main():
    src, dst = sys.argv[1], sys.argv[2]
    ds = Dataset.load(src)
    for prefix in ("static", "target"):
        cam = getattr(ds, f"obs_{prefix}_cam")
        keep = cam == 0
        setattr(ds, f"obs_{prefix}_frame", getattr(ds, f"obs_{prefix}_frame")[keep])
        setattr(ds, f"obs_{prefix}_cam", cam[keep])
        setattr(ds, f"obs_{prefix}_feat", getattr(ds, f"obs_{prefix}_feat")[keep])
        setattr(ds, f"obs_{prefix}_uv", getattr(ds, f"obs_{prefix}_uv")[keep])
    ds.meta["mono"] = True
    ds.meta["target_init"] = "multiview"
    ds.save(dst)
    n = len(ds.frame_t)
    print(f"saved {dst}: static obs/frame {len(ds.obs_static_frame)/n:.1f}, "
          f"target obs/frame {len(ds.obs_target_frame)/n:.1f}")


if __name__ == "__main__":
    main()
