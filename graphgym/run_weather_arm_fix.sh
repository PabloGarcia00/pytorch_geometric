#!/usr/bin/env bash
# Two fixes to the dual-channel weather arm (no-weather / CSI / GHI),
# split across the two currently-idle GPUs (0 and 3 -- 1 and 2 are busy
# with an unrelated job and must not be touched):
#
#   1. CVAE's base + CSI + GHI configs are still on the OLD day/night
#      threshold (0.005, == 245W) from before the Nov 2026 50W-threshold
#      fix. Full retrain, all 3 seeds, destructive (--repeat 3 with no
#      auto_resume) -- the old-threshold results are invalid and must be
#      replaced outright, not appended to.
#   2. The other 6 architectures' GHI condition only has seed 0 trained
#      (vs. 3 seeds for their own base/CSI) -- no threshold concept for
#      them, just fill in seeds 1-2. Safe-append pattern (--repeat 2
#      seed 1 train.auto_resume True), matching
#      scripts/run_5min_dualmask_seeds12.sh's precedent -- does not touch
#      the existing seed-0 dir.
#
# GPU0: CVAE no-weather retrain (the single longest job, ~390min/seed).
# GPU3: CVAE CSI + GHI retrains, then the 6 other archs' GHI seed-1/2 fill,
#       sequential -- roughly balances total wall time against GPU0.
set -uo pipefail
PY=/home/sagemaker-user/.conda/envs/graphgym/bin/python
mkdir -p logs

run_seq() {
  local gpu=$1; shift
  for job in "$@"; do
    name=$(echo "$job" | tr ' /=' '_')
    CUDA_VISIBLE_DEVICES=$gpu $PY main.py $job num_threads 6 \
        > "logs/weatherfix_${name}.log" 2>&1
  done
}

run_seq 0 \
  "--cfg configs/baseline_cvae_dual_nomask_grid_sweep_weather_only/baseline_cvae_dual_nomask-wx=False.yaml --repeat 3" \
  &

run_seq 3 \
  "--cfg configs/baseline_cvae_dual_nomask_grid_sweep_weather_only/baseline_cvae_dual_nomask-wx=True.yaml --repeat 3" \
  "--cfg configs/baseline_cvae_dual_nomask_ghi_grid_sweep_weather_only/baseline_cvae_dual_nomask_ghi-wx=True.yaml --repeat 3" \
  "--cfg configs/baseline_knn_dual_ghi_grid_sweep_weather_only/baseline_knn_dual_ghi-wx=True.yaml --repeat 2 seed 1 train.auto_resume True" \
  "--cfg configs/baseline_linear_dual_ghi_grid_sweep_weather_only/baseline_linear_dual_ghi-wx=True.yaml --repeat 2 seed 1 train.auto_resume True" \
  "--cfg configs/baseline_svr_dual_ghi_grid_sweep_weather_only/baseline_svr_dual_ghi-wx=True.yaml --repeat 2 seed 1 train.auto_resume True" \
  "--cfg configs/baseline_mlp_dual_nomask_ghi_grid_sweep_weather_only/baseline_mlp_dual_nomask_ghi-wx=True.yaml --repeat 2 seed 1 train.auto_resume True" \
  "--cfg configs/baseline_lstm_dual_nomask_ghi_grid_sweep_weather_only/baseline_lstm_dual_nomask_ghi-wx=True.yaml --repeat 2 seed 1 train.auto_resume True" \
  "--cfg configs/earne_learned_corr_dual_ghi_grid_sweep_weather_only/earne_learned_corr_dual_ghi-wx=True.yaml --repeat 2 seed 1 train.auto_resume True" \
  &

wait
echo "ALL WEATHER-ARM FIX RUNS DONE"
