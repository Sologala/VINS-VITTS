# VILTT Reproduction (MuJoCo + Python)

Reproduction of:

> K. Eckenhoff, Y. Yang, P. Geneva, G. Huang, **"Tightly-Coupled Visual-Inertial
> Localization and 3-D Rigid-Body Target Tracking"**, IEEE RA-L / ICRA 2019.

The estimator (MSCKF-based VINS + tightly-coupled 3-D rigid-body target
tracking, target motion Model 2) is implemented from scratch in Python, and the
simulation environment is built with MuJoCo (synthetic stereo feature
projections, 1 px pixel noise, ADIS16448-like IMU noise, occlusion checking).
A rendered-feature vision frontend (MuJoCo stereo rendering + FAST/KLT +
8-point RANSAC + rembg or segmentation masks) is also included
(`viltts/frontend/`, `run_frontend.py`).
Full report (Chinese): [`docs/report.md`](docs/report.md).

## Results at a glance

10-seed Monte-Carlo (mean ± std): relative position RMSE **0.115 ± 0.038 m**,
target position 0.118 ± 0.038 m, robot position 0.212 ± 0.065 m, target
orientation 3.81 ± 2.01°, robot orientation 1.08 ± 0.37°.

**Trajectories (GT vs. estimate, SE(3)-aligned)**

![3D and top-down trajectories](results/figures/traj_3d_topdown.png)

**Errors over time (seed 0)**

![errors over time](results/figures/errors_over_time.png)

**Monte-Carlo (10 seeds) vs. paper Table I (dotted)**

![Monte-Carlo RMSE](results/figures/mc_summary.png)

**Representative-point occlusion experiment** (representative point hidden for
10 s; full VILTT keeps tracking via the other rigid-body target features,
rep-point-only drifts)

![occlusion experiment](results/figures/occlusion_experiment.png)

**Ablation** (full VILTT / rep-point only / VINS only + open-loop target)

![ablation](results/figures/ablation.png)

**Simulation video** (MuJoCo 3D scene + top-down trajectories, 30 s, 10 fps):
[`results/video/viltts_sim.mp4`](results/video/viltts_sim.mp4)

![video sample frame](results/figures/video_sample_frame.png)

More figures (synthetic camera observations, robot camera view, Monte-Carlo
curves): [`results/figures/`](results/figures).

## Vision frontend

Beyond the synthetic-feature pipeline, a rendered-feature frontend is included
(`run_frontend.py`): MuJoCo stereo rendering + FAST/KLT tracking + 8-point
RANSAC + target segmentation (MuJoCo segmentation maps or rembg/u2net) +
marker-less representative point, feeding the same estimator unchanged.
Three variants are compared (10-seed Monte-Carlo):

![frontend position comparison](results/figures/frontend_position.png)

![frontend orientation comparison](results/figures/frontend_orientation.png)

| variant | rel pos RMSE | target pos | robot pos | target orient | robot orient |
|---|---|---|---|---|---|
| S (synthetic) | 0.115 ± 0.038 m | 0.118 ± 0.038 m | 0.212 ± 0.065 m | 3.8 ± 2.0° | 1.1 ± 0.4° |
| F-seg (MuJoCo mask) | 0.654 ± 0.028 m | 0.664 ± 0.022 m | 0.646 ± 0.136 m | 71.0 ± 4.5° | 2.7 ± 0.6° |
| F-rembg (u2net mask) | 0.747 ± 0.063 m | 0.801 ± 0.028 m | 0.868 ± 0.114 m | 38.4 ± 10.1° | 4.4 ± 0.4° |

**rembg mask quality** (IoU vs. MuJoCo ground-truth segmentation; bimodal —
~58% of frames >0.6, ~20% of frames near-total failure):

![rembg IoU](results/figures/rembg_iou.png)

**Frontend videos** (stereo renders with tracked FAST/KLT features, mask
boundary and representative point, plus trajectory/error panels; 30 s, 10 fps):

- [`results/video/viltts_frontend_Fseg.mp4`](results/video/viltts_frontend_Fseg.mp4) — MuJoCo segmentation mask
- [`results/video/viltts_frontend_Frembg.mp4`](results/video/viltts_frontend_Frembg.mp4) — rembg/u2net mask (with per-frame IoU)

The gap between S and F-seg isolates the feature-noise cost of a real frontend;
the gap between F-seg and F-rembg isolates the segmentation-error cost
(mostly target orientation, 38.4° vs 71.0° in the opposite direction — the
larger dilated rembg mask keeps more target features, 29.7 vs 25.9 per frame).
