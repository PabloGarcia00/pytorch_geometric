#!/usr/bin/env bash
# First-pass (repeat=1) training for the DUAL-READ GHI weather sweep -- 7
# architectures, wx=True only (wx=False reused from the existing dual CSI
# "off" checkpoints, same reasoning as the single-read version: weather
# input is gated behind `if weather_mode:` in every architecture, so the
# "off" condition is identical regardless of CSI vs GHI).
#
# One architecture-pair per GPU, sequential within each GPU -- CVAE gets
# its own GPU (OOM history when sharing).
#
# Usage:
#   bash run_weather_ghi_dual_sweep.sh
set -uo pipefail
PY=/home/sagemaker-user/.conda/envs/graphgym/bin/python
mkdir -p logs

run_pair() {
  local gpu=$1; shift
  for cfg in "$@"; do
    name=$(basename "$cfg" .yaml)
    CUDA_VISIBLE_DEVICES=$gpu $PY main.py --cfg "$cfg" --repeat 1 num_threads 6 \
        > "logs/train_${name}.log" 2>&1
  done
}

run_pair 1 \
  configs/baseline_cvae_dual_nomask_ghi_grid_sweep_weather_only/baseline_cvae_dual_nomask_ghi-wx=True.yaml &

run_pair 2 \
  configs/earne_learned_corr_dual_ghi_grid_sweep_weather_only/earne_learned_corr_dual_ghi-wx=True.yaml \
  configs/baseline_lstm_dual_nomask_ghi_grid_sweep_weather_only/baseline_lstm_dual_nomask_ghi-wx=True.yaml &

run_pair 3 \
  configs/baseline_mlp_dual_nomask_ghi_grid_sweep_weather_only/baseline_mlp_dual_nomask_ghi-wx=True.yaml \
  configs/baseline_linear_dual_ghi_grid_sweep_weather_only/baseline_linear_dual_ghi-wx=True.yaml &

run_pair 0 \
  configs/baseline_svr_dual_ghi_grid_sweep_weather_only/baseline_svr_dual_ghi-wx=True.yaml \
  configs/baseline_knn_dual_ghi_grid_sweep_weather_only/baseline_knn_dual_ghi-wx=True.yaml &

wait
echo "ALL DUAL GHI WEATHER SWEEP RUNS DONE"
