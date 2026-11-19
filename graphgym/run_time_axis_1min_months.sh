#!/usr/bin/env bash
# January + June stratified pseudo-1-min sweep, all 3 seeds, all 7
# architectures -- replaces both the earlier 864-tick-window run and the
# (stopped, not feasible) full-val+test-range run. See
# time_axis_1min_sweep.py's run() comment and --months help text.
#
# Usage: ./run_time_axis_1min_months.sh <gpu> <arch...>
PY=/home/sagemaker-user/.conda/envs/graphgym/bin/python
GPU=$1; shift
mkdir -p logs
for arch in "$@"; do
  # KNN is deterministic (cache-fit, no seed-dependent randomness in this
  # script -- it doesn't call seed_everything()) -- seed 0 only, matching
  # this project's established convention everywhere else.
  seeds="0 1 2"
  [ "$arch" = "knn" ] && seeds="0"
  for seed in $seeds; do
    # KNN (deterministic cache-fit) never writes a checkpoint -- fall back
    # to a nonexistent dummy path, same as run_time_axis_1min.sh's own
    # convention; load_model_and_dataset's CACHE_FIT_MODEL_TYPES branch
    # calls fit_cache() instead of loading a state_dict for this model type,
    # so the path is never actually opened. A missing ckpt for any OTHER
    # architecture is a real problem and should still be skipped.
    ckpt=$(ls results/res_eval_${arch}_5min_dualmask/${seed}/ckpt/*.ckpt 2>/dev/null | head -1)
    if [ -z "$ckpt" ]; then
      if [ "$arch" = "knn" ]; then
        ckpt="results/res_eval_knn_5min_dualmask/${seed}/ckpt/none.ckpt"
      else
        echo "SKIP $arch seed=$seed -- no checkpoint" >> logs/time_axis_1min_${arch}_months.log
        continue
      fi
    fi
    CUDA_VISIBLE_DEVICES=$GPU $PY notebooks/time_axis_1min_sweep.py --arch $arch \
      --cfg configs/pyg/res_eval_${arch}_5min_dualmask.yaml --ckpt "$ckpt" \
      >> logs/time_axis_1min_${arch}_months.log 2>&1
  done
done
