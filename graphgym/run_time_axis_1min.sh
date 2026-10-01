#!/usr/bin/env bash
# Pseudo-1-min sweep (frozen + online-fine-tuned), seed 0, all 7 architectures.
# Usage: ./run_time_axis_1min.sh <gpu> <arch...>
PY=/home/sagemaker-user/.conda/envs/graphgym/bin/python
GPU=$1; shift
mkdir -p logs
for arch in "$@"; do
  ckpt=$(ls results/res_eval_${arch}_5min_dualmask/0/ckpt/*.ckpt 2>/dev/null | head -1)
  ckpt=${ckpt:-results/res_eval_${arch}_5min_dualmask/0/ckpt/none.ckpt}
  CUDA_VISIBLE_DEVICES=$GPU $PY notebooks/time_axis_1min_sweep.py --arch $arch \
    --cfg configs/pyg/res_eval_${arch}_5min_dualmask.yaml --ckpt "$ckpt" \
    > logs/time_axis_1min_${arch}.log 2>&1
done
