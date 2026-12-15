#!/usr/bin/env bash
# End-to-end reproduction pipeline.
set -euo pipefail
export PYTHONPATH=.

# 1) synthetic baseline (S) on the planar scene
python3 run_sim.py --mode planar --out data/viltts_S.npz

# 2) vision frontend (F-seg: MuJoCo segmentation masks)
MUJOCO_GL=egl python3 run_frontend.py --mode seg --out data/viltts_Fseg.npz

# 3) vision frontend (F-rembg: u2net salient-object masks, CPU)
MUJOCO_GL=egl python3 run_frontend.py --mode rembg --out data/viltts_Frembg.npz

# 4) estimator: single runs + Monte-Carlo for all three variants
python3 run_est.py --data data/viltts_S.npz --seed 0   # -> results/est_seed0.npz (used by run_viz)
python3 run_est.py --data data/viltts_Fseg.npz --seed 0 --out results/est_Fseg_seed0.npz
python3 run_est.py --data data/viltts_Frembg.npz --seed 0 --out results/est_Frembg_seed0.npz
python3 run_mc.py --data data/viltts_S.npz --seeds 10 --save-curves --out results/mc_S.json
python3 run_mc.py --data data/viltts_Fseg.npz --seeds 10 --save-curves --out results/mc_Fseg.json
python3 run_mc.py --data data/viltts_Frembg.npz --seeds 10 --save-curves --out results/mc_Frembg.json

# 5) figures and videos
python3 run_viz.py
python3 run_frontend_viz.py
MUJOCO_GL=egl python3 run_video.py --data data/viltts_S.npz
MUJOCO_GL=egl python3 run_frontend_video.py --data data/viltts_Fseg.npz \
  --est results/est_Fseg_seed0.npz --mask seg --out results/video/viltts_frontend_Fseg.mp4
MUJOCO_GL=egl python3 run_frontend_video.py --data data/viltts_Frembg.npz \
  --est results/est_Frembg_seed0.npz --mask rembg --out results/video/viltts_frontend_Frembg.mp4

# 6) summary tables
python3 tools/frontend_summary.py
