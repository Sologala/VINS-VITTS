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

10-seed Monte-Carlo (mean ± std): relative position RMSE **0.141 ± 0.076 m**,
target position 0.153 ± 0.066 m, robot position 0.212 ± 0.081 m, target
orientation 4.30 ± 2.15°, robot orientation 1.25 ± 0.37°.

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
| S (synthetic) | 0.141 ± 0.076 m | 0.153 ± 0.066 m | 0.212 ± 0.081 m | 4.3 ± 2.2° | 1.3 ± 0.4° |
| F-seg (MuJoCo mask) | 0.759 ± 0.028 m | 0.527 ± 0.021 m | 1.013 ± 0.166 m | 24.1 ± 1.5° | 4.8 ± 0.6° |
| F-rembg (u2net mask) | 0.678 ± 0.070 m | 0.678 ± 0.060 m | 0.636 ± 0.150 m | 52.7 ± 20.7° | 3.3 ± 0.7° |

**rembg mask quality** (IoU vs. MuJoCo ground-truth segmentation; bimodal —
most frames >0.6, ~28% of frames near-total failure):

![rembg IoU](results/figures/rembg_iou.png)

**Frontend videos** (stereo renders with tracked FAST/KLT features, mask
boundary and representative point, plus trajectory/error panels; 30 s, 10 fps):

- [`results/video/viltts_frontend_Fseg.mp4`](results/video/viltts_frontend_Fseg.mp4) — MuJoCo segmentation mask
- [`results/video/viltts_frontend_Frembg.mp4`](results/video/viltts_frontend_Frembg.mp4) — rembg/u2net mask (with per-frame IoU)

The gap between S and F-seg isolates the feature-noise cost of a real frontend;
the gap between F-seg and F-rembg isolates the segmentation-error cost
(mostly target orientation, 52.7° vs 24.1°).
