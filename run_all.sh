#!/usr/bin/env bash
# End-to-end reproduction pipeline (limited CPU is left to the caller, e.g.
# `OMP_NUM_THREADS=1 nice -n 10 taskset -c 0,1 ./run_all.sh`).
set -euo pipefail
export PYTHONPATH=.

python3 run_sim.py --duration 30
python3 run_est.py --seed 0
python3 run_mc.py --seeds 10 --save-curves
python3 run_occlusion.py --seed 0 --t0 10 --t1 20
python3 run_ablation.py --seed 0
python3 run_viz.py
MUJOCO_GL=egl python3 run_video.py
python3 tools/summarize_results.py
