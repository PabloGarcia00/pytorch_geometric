#!/usr/bin/env bash
# Adds seeds 1 and 2 to the six gradient-trained 5-min dual+mask runs (seed 0 exists;
# KNN excluded: deterministic, 1 seed). All six share one GPU, one process each.
# NOTE: train.auto_resume True is REQUIRED -- without it set_out_dir() rm -rf's results/<run>/
# (seed 0 included). `seed 1` + --repeat 2 -> run dirs 1 and 2 (dir name = cfg.seed before increment).
# main.py re-dumps config.yaml (seed: 1); the pristine copy is restored afterwards.
# Usage: ./run_5min_dualmask_seeds12.sh <gpu>
GPU=${1:-0}
PY=/home/sagemaker-user/.conda/envs/graphgym/bin/python
mkdir -p logs
for arch in cvae gnn lstm mlp linear svr; do
  (
    r=results/res_eval_${arch}_5min_dualmask
    cp -a $r/config.yaml logs/${arch}_5min_dualmask_config.orig.yaml
    CUDA_VISIBLE_DEVICES=$GPU $PY main.py --cfg configs/pyg/res_eval_${arch}_5min_dualmask.yaml \
        --repeat 2 seed 1 train.auto_resume True > logs/train_${arch}_5min_dualmask_seeds12.log 2>&1
    cp -a logs/${arch}_5min_dualmask_config.orig.yaml $r/config.yaml
  ) &
done
wait
