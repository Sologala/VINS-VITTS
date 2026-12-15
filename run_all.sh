#!/usr/bin/env bash
# End-to-end reproduction pipeline (limit CPU, e.g.:
#   OMP_NUM_THREADS=1 nice -n 10 taskset -c 0,1 ./run_all.sh)
set -euo pipefail
export PYTHONPATH=.

# 1) synthetic baseline (S) on the planar scene
python3 run_sim.py --mode planar --out data/viltts_S.npz

# 2) vision frontend (F-seg: MuJoCo segmentation masks)
MUJOCO_GL=egl python3 run_frontend.py --mode seg --out data/viltts_Fseg.npz

# 3) vision frontend (F-rembg: u2net salient-object masks, CPU)
MUJOCO_GL=egl python3 run_frontend.py --mode rembg --out data/viltts_Frembg.npz

# 4) estimator: single runs + Monte-Carlo for all three variants
for ds in data/viltts_S.npz data/viltts_Fseg.npz data/viltts_Frembg.npz; do
  python3 run_est.py --data "$ds" --seed 0
done
python3 run_mc.py --data data/viltts_S.npz --seeds 10 --save-curves --out results/mc_S.json
python3 run_mc.py --data data/viltts_Fseg.npz --seeds 10 --save-curves --out results/mc_Fseg.json
python3 run_mc.py --data data/viltts_Frembg.npz --seeds 10 --save-curves --out results/mc_Frembg.json

# 5) figures
python3 run_viz.py
python3 run_frontend_viz.py
MUJOCO_GL=egl python3 run_video.py

# 6) summary tables
python3 tools/frontend_summary.py
