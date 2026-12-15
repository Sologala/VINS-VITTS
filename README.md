# VILTT Reproduction (MuJoCo + Python)

Reproduction of:

> K. Eckenhoff, Y. Yang, P. Geneva, G. Huang, **"Tightly-Coupled Visual-Inertial
> Localization and 3-D Rigid-Body Target Tracking"**, IEEE RA-L / ICRA 2019.

The estimator (MSCKF-based VINS + tightly-coupled 3-D rigid-body target
tracking, target motion Model 2) is implemented from scratch in Python, and the
simulation environment is built with MuJoCo (synthetic stereo feature
projections, 1 px pixel noise, ADIS16448-like IMU noise, occlusion checking).
Full report (Chinese): [`docs/report.md`](docs/report.md).

## Results at a glance

10-seed Monte-Carlo (mean ± std): relative position RMSE **0.149 ± 0.063 m**,
target position 0.147 ± 0.050 m, robot position 0.267 ± 0.119 m, target
orientation 4.53 ± 2.12°, robot orientation 1.48 ± 0.61°.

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
