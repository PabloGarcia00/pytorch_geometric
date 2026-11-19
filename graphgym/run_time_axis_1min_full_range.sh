#!/usr/bin/env bash
# Full-test-range (n_ticks=0 => all ~47,304 ticks, not the earlier 864-tick
# sub-window) pseudo-1-min sweep, all 3 seeds, all 7 architectures. See
# time_axis_1min_sweep.py's run() comment: real 1-min coverage was confirmed
# high throughout the full test range (93% mean household coverage, no
# month drops below ~85%), so the earlier short-window restriction wasn't
# necessary -- this re-does seeds 0-2 at full range, OVERWRITING the
# previous 864-tick-window notebooks/time_axis_runs/*_seed{0,1,2}.csv files.
#
# Usage: ./run_time_axis_1min_full_range.sh <gpu> <arch...>
PY=/home/sagemaker-user/.conda/envs/graphgym/bin/python
GPU=$1; shift
mkdir -p logs
for arch in "$@"; do
  for seed in 0 1 2; do
    ckpt=$(ls results/res_eval_${arch}_5min_dualmask/${seed}/ckpt/*.ckpt 2>/dev/null | head -1)
    if [ -z "$ckpt" ]; then
      echo "SKIP $arch seed=$seed -- no checkpoint" >> logs/time_axis_1min_${arch}_fullrange.log
      continue
    fi
    CUDA_VISIBLE_DEVICES=$GPU $PY notebooks/time_axis_1min_sweep.py --arch $arch \
      --cfg configs/pyg/res_eval_${arch}_5min_dualmask.yaml --ckpt "$ckpt" \
      >> logs/time_axis_1min_${arch}_fullrange.log 2>&1
  done
done
