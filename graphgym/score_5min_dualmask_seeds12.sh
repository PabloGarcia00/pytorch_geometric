#!/usr/bin/env bash
# Waits for CVAE seeds 1-2 training to finish, then scores ONLY seeds 1 and 2 of the
# res_eval_*_5min_dualmask runs (seed 0 rows untouched via --seeds). Non-CVAE on CPU,
# CVAE serial (--workers 1) so it can use the GPU.
PY=/home/sagemaker-user/.conda/envs/graphgym/bin/python
cd "$(dirname "$0")"
while pgrep -f "main.py --cfg configs/pyg/res_eval_cvae_5min_dualmask" >/dev/null; do sleep 60; done
until diff -q logs/cvae_5min_dualmask_config.orig.yaml results/res_eval_cvae_5min_dualmask/config.yaml >/dev/null; do sleep 10; done
echo "[$(date -u)] CVAE training finished; scoring non-CVAE"
$PY notebooks/calculate_metrics.py --seeds 1,2 --workers 64 --run-name-glob 'res_eval_[glmns]*_5min_dualmask'
echo "[$(date -u)] scoring CVAE (GPU, serial)"
CUDA_VISIBLE_DEVICES=1 $PY notebooks/calculate_metrics.py --seeds 1,2 --workers 1 --run-name-glob 'res_eval_cvae_5min_dualmask'
echo "[$(date -u)] SCORING DONE"
