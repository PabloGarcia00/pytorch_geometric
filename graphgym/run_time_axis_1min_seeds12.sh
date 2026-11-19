#!/usr/bin/env bash
# Pseudo-1-min sweep (frozen + online-fine-tuned vs 5-min control), seeds 1
# and 2, for the 6 gradient-trained architectures (KNN excluded --
# deterministic, seed 0 only, already covers it). Mirrors
# run_time_axis_1min.sh's seed-0 pass; the seed is inferred by
# time_axis_1min_sweep.py from the checkpoint path itself
# (Path(ckpt).parents[1].name), so just pointing at each seed's own
# checkpoint is sufficient -- output lands at
# notebooks/time_axis_runs/{arch}_seed{1,2}.csv.
#
# Usage: ./run_time_axis_1min_seeds12.sh <gpu> <arch...>
PY=/home/sagemaker-user/.conda/envs/graphgym/bin/python
GPU=$1; shift
mkdir -p logs
for arch in "$@"; do
  for seed in 1 2; do
    ckpt=$(ls results/res_eval_${arch}_5min_dualmask/${seed}/ckpt/*.ckpt 2>/dev/null | head -1)
    if [ -z "$ckpt" ]; then
      echo "SKIP $arch seed=$seed -- no checkpoint" >> logs/time_axis_1min_${arch}_seeds12.log
      continue
    fi
    CUDA_VISIBLE_DEVICES=$GPU $PY notebooks/time_axis_1min_sweep.py --arch $arch \
      --cfg configs/pyg/res_eval_${arch}_5min_dualmask.yaml --ckpt "$ckpt" \
      >> logs/time_axis_1min_${arch}_seeds12.log 2>&1
  done
done
