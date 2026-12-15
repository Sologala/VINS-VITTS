# VILTT Reproduction (MuJoCo + Python)

> 飞书文档（完整报告 + 图 + 视频）：https://my.feishu.cn/docx/HDhId0Gjio101NxVanwcui2onEn

Reproduction of:

> K. Eckenhoff, Y. Yang, P. Geneva, G. Huang, **"Tightly-Coupled Visual-Inertial
> Localization and 3-D Rigid-Body Target Tracking"**, IEEE RA-L / ICRA 2019.

The estimator (MSCKF-based VINS + tightly-coupled 3-D rigid-body target
tracking, target motion Model 2) is implemented from scratch in Python, and the
simulation environment is built with MuJoCo (synthetic feature projections,
1 px pixel noise, ADIS16448-like IMU noise, visibility/occlusion checks).

## Layout

```
viltts/
  lie.py                JPL quaternion / SO(3) utilities
  config.py             simulation + sensor configuration
  sim/
    trajectories.py     scripted 3-D trajectories (tracking robot + target)
    features.py         target-box features, static features, projection, occlusion
    sensors.py          camera intrinsics/extrinsics, clean IMU synthesis
    generate.py         dataset generator (clean measurements + ground truth)
    dataset.py          npz dataset container
  est/
    state.py            EKF state (+clones, target, target features) & covariance
    propagator.py       IMU + target propagation (covariance via van Loan / Taylor)
    motion_models.py    target motion model (Model 2: constant local velocity)
    measurement.py      pinhole projection + Jacobians
    updater_static.py   MSCKF static-feature nullspace update
    updater_target.py   rep-point & in-state target-feature updates
    ekf.py              EKF update
    vio.py              VILTT filter main loop
run_sim.py              generate dataset
run_est.py              run estimator (single seed) + RMSE metrics
run_mc.py               Monte-Carlo over noise seeds
run_occlusion.py        representative-point occlusion experiment
run_ablation.py         ablation (full / rep-only / VINS-only)
run_viz.py              figures -> results/figures/
run_video.py            MuJoCo rendered video -> results/video/
docs/report.md          full report (Chinese) with all results/figures
run_all.sh              end-to-end pipeline script
results/figures/        all figures (trajectories, errors, MC, occlusion, ablation)
results/video/viltts_sim.mp4   MuJoCo rendered video
```

## Quick start

```bash
pip install mujoco scipy numpy matplotlib pyyaml

# 1) simulation dataset (clean measurements + ground truth)
python run_sim.py --duration 30

# 2) single estimator run
python run_est.py --seed 0

# 3) Monte-Carlo over seeds
python run_mc.py --seeds 10 --save-curves

# 4) occlusion + ablation experiments
python run_occlusion.py --seed 0 --t0 10 --t1 20
python run_ablation.py --seed 0

# 5) figures and video
python run_viz.py
MUJOCO_GL=egl python run_video.py
```

## Notes

* JPL quaternion convention: `q = [qv; qw]`, `C(q)` maps global -> body,
  `q_new = exp(dtheta) ⊗ q` for error updates.
* Estimator state: 15-dim IMU + 6-dim clones (20-frame sliding window) +
  12-dim target (Model 2) + 3-dim in-state target features.
* Global pose and (for Model 2) initial target orientation are unobservable,
  so "absolute" errors are evaluated after SE(3) alignment and target
  orientation error is evaluated as relative orientation w.r.t. the first frame.
