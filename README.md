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

**Simulation video** (MuJoCo 3D scene + top-down trajectories, 30 s, 10 fps;
GIF preview below, full-res MP4: [`results/video/viltts_sim.mp4`](results/video/viltts_sim.mp4)):

![simulation video](results/video/viltts_sim.gif)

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
boundary and representative point, plus trajectory/error panels; 30 s, 10 fps;
GIF previews below, full-res MP4s in [`results/video/`](results/video)):

F-seg (MuJoCo segmentation mask) — [`viltts_frontend_Fseg.mp4`](results/video/viltts_frontend_Fseg.mp4):

![frontend video F-seg](results/video/viltts_frontend_Fseg.gif)

F-rembg (rembg/u2net mask, with per-frame IoU) — [`viltts_frontend_Frembg.mp4`](results/video/viltts_frontend_Frembg.mp4):

![frontend video F-rembg](results/video/viltts_frontend_Frembg.gif)

The gap between S and F-seg isolates the feature-noise cost of a real frontend;
the gap between F-seg and F-rembg isolates the segmentation-error cost
(mostly target orientation, 38.4° vs 71.0° in the opposite direction — the
larger dilated rembg mask keeps more target features, 29.7 vs 25.9 per frame).

## Boat scenario (target at >20 m)

A 4.5 m sail-ship model (Quaternius "Sail Ship", CC0, via poly.pizza —
`assets/models/sail_ship.obj`) floats on a textured water plane with buoys and
islets as static landmarks, moving on a 3 m-radius circle;
the camera platform orbits at 25.5 m radius / 8 m altitude so the camera–target
range is **21.7–31.1 m** (`--scene boat` in `run_sim.py` / `run_frontend.py`,
layout in `viltts/sim/boat_layout.py`, rendered scene in `viltts/frontend/scene.py`).
With the 0.1 m stereo baseline the disparity at 25 m is only ~2.2 px (single-frame
stereo depth noise σ_z ≈ 15 m), so the boat datasets use multi-view target-feature
initialisation over the clone window (`target_init="multiview"`). (The synthetic
S pipeline keeps a 4 m box approximation for feature sampling; only the rendered
frontend uses the downloaded mesh.)

| variant | rel pos RMSE | target pos | robot pos | target orient | robot orient |
|---|---|---|---|---|---|
| S (synthetic) | 0.619 ± 0.268 m | 0.476 ± 0.204 m | 0.506 ± 0.400 m | 4.1 ± 1.7° | 1.1 ± 0.5° |
| F-seg (frontend) | 1.505 ± 0.567 m | 1.227 ± 0.390 m | 1.973 ± 0.228 m | 98.4 ± 2.7° | 1.2 ± 0.3° |

![boat Monte-Carlo](results/figures/boat_mc.png)

**Boat frontend video** (F-seg; MP4: [`results/video/viltts_boat_Fseg.mp4`](results/video/viltts_boat_Fseg.mp4)):

![boat frontend video](results/video/viltts_boat_Fseg.gif)

Without multi-view initialisation the synthetic boat run diverges (rel 31.4 m,
120° at seed 0) because of the stereo depth noise; the rendered frontend at 25 m
degrades much more (boat ≈ 70 px, noisy KLT target tracks, target-orientation drift).

## Figure-8 target + following UAV

A new trajectory preset (`--scene follow8`; `target_path="figure8"`,
`robot_mode="follow"` in `viltts/config.py`): the box target drives a Gerono
figure-8 ($x=6\sin\omega t$, $y=5\sin\omega t\cos\omega t$, $\omega=0.25$ rad/s,
yaw follows the heading, ±0.69 rad/s), and the camera platform (UAV) trails
6 m behind along the target heading at 3 m altitude, always looking at the
target (range ≈ 6.9 m).

![follow8 trajectories](results/figures/follow8_traj.png)

| variant | rel pos RMSE | target pos | UAV pos | target orient | UAV orient |
|---|---|---|---|---|---|
| S (synthetic) | 0.457 ± 0.345 m | 0.487 ± 0.350 m | 0.239 ± 0.111 m | 10.5 ± 9.6° | 1.2 ± 0.7° |
| F-seg (frontend) | 0.205 ± 0.024 m | 0.327 ± 0.037 m | 0.295 ± 0.047 m | 47.6 ± 8.1° | 1.2 ± 0.3° |

![follow8 Monte-Carlo](results/figures/follow8_mc.png)

**Follow8 videos**: simulation scene [`viltts_follow8_sim.mp4`](results/video/viltts_follow8_sim.mp4)
and frontend [`viltts_follow8_Fseg.mp4`](results/video/viltts_follow8_Fseg.mp4):

![follow8 simulation](results/video/viltts_follow8_sim.gif)

![follow8 frontend](results/video/viltts_follow8_Fseg.gif)

## Monocular mode

The estimator is an MSCKF and works monocularly as well: `tools/make_mono_dataset.py`
drops all right-camera observations (target features then use the multi-view
initialisation), and the frontend has a mono tracker (`run_frontend.py --mono`,
`FeatureTracker(mono=True)`: left camera only, no stereo KLT / disparity gating,
multi-frame rep re-anchoring). 10-seed Monte-Carlo on the land scene:

| variant | rel pos RMSE | target pos | robot pos | target orient | robot orient |
|---|---|---|---|---|---|
| Stereo S | 0.115 ± 0.038 m | 0.118 ± 0.038 m | 0.212 ± 0.065 m | 3.8 ± 2.0° | 1.1 ± 0.4° |
| Mono S | 0.362 ± 0.107 m | 0.446 ± 0.152 m | 0.386 ± 0.073 m | 4.0 ± 2.0° | 1.5 ± 0.5° |
| Stereo F-seg | 0.654 ± 0.028 m | 0.664 ± 0.022 m | 0.646 ± 0.136 m | 71.0 ± 4.5° | 2.7 ± 0.6° |
| Mono F-seg | 5.122 ± 1.177 m | 2.209 ± 0.301 m | 0.553 ± 0.134 m | 60.2 ± 17.6° | 1.6 ± 0.4° |

![stereo vs mono](results/figures/mono_compare.png)

**Monocular videos** (left camera only; MP4s in [`results/video/`](results/video)):
synthetic S [`viltts_S_mono.mp4`](results/video/viltts_S_mono.mp4) and frontend
[`viltts_Fseg_mono.mp4`](results/video/viltts_Fseg_mono.mp4):

![mono S video](results/video/viltts_S_mono.gif)

![mono F-seg video](results/video/viltts_Fseg_mono.gif)

## Car on an S-curve (following UAV, external 3D model)

The `--scene car` preset drives a downloaded open 3D model — IvOfficial's
"Mazda RX-7" (CC-BY 4.0 via poly.pizza, 4.3 m, `assets/models/mazda_rx7.obj`) —
along a large S curve ($x=1.2(t-15)$, $y=5.5\sin(0.2094(t-15))$: 36 m long,
±5.5 m lateral, one full S in 30 s, heading-following), while the camera
platform follows 6 m behind at 3 m altitude (range ≈ 8.5 m). The rendered
frontend uses the model mesh (box-projected UVs + procedural gradient
texture); the synthetic S pipeline keeps a box approximation for features.
Model sources/licenses: [`assets/models/README.md`](assets/models/README.md).

| variant | rel pos RMSE | target pos | UAV pos | target orient | UAV orient |
|---|---|---|---|---|---|
| S (synthetic) | 0.066 ± 0.022 m | 0.285 ± 0.158 m | 0.275 ± 0.150 m | 2.8 ± 1.4° | 1.05 ± 0.47° |
| F-seg (frontend + model) | 0.164 ± 0.031 m | 0.428 ± 0.136 m | 0.433 ± 0.168 m | 22.7 ± 3.9° | 1.15 ± 0.46° |

![car trajectories](results/figures/car_traj.png)

![car Monte-Carlo](results/figures/car_mc.png)

**Car videos**: simulation [`viltts_car_sim.mp4`](results/video/viltts_car_sim.mp4)
and frontend [`viltts_car_Fseg.mp4`](results/video/viltts_car_Fseg.mp4):

![car simulation video](results/video/viltts_car_sim.gif)

![car frontend video](results/video/viltts_car_Fseg.gif)
