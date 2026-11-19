#!/bin/bash
# Waits for a GPU that is effectively idle (>=13500MiB free out of 15360 --
# this config has OOM'd 3x sharing a GPU with even one other CVAE job, so it
# needs the whole card to itself, not just a loose free-memory snapshot),
# then launches res_eval_cvae_5min_dualmask there exclusively. If the run
# still OOMs (detected by grepping its own log), loops and retries instead
# of falsely declaring success -- Lightning swallows the OOM internally so
# the python process exits 0 even on a crashed run.
cd /home/sagemaker-user/pytorch_geometric/graphgym
PY=/home/sagemaker-user/.conda/envs/graphgym/bin/python
THRESH=13500
LOG=logs/queue_res_eval_5min.log

while true; do
  for gpu in 0 1 2 3; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i "$gpu")
    if [ "$free" -ge "$THRESH" ]; then
      echo "$(date): GPU $gpu has ${free}MiB free (idle), launching res_eval_cvae_5min_dualmask there" >> "$LOG"
      : > logs/rerun_res_eval_cvae_5min_dualmask.log
      CUDA_VISIBLE_DEVICES=$gpu $PY main.py --cfg configs/pyg/res_eval_cvae_5min_dualmask.yaml --repeat 3 >> logs/rerun_res_eval_cvae_5min_dualmask.log 2>&1
      rc=$?
      if grep -q "OutOfMemoryError" logs/rerun_res_eval_cvae_5min_dualmask.log; then
        echo "$(date): OOM'd again on GPU $gpu despite ${free}MiB free snapshot -- retrying" >> "$LOG"
        continue
      fi
      echo "$(date): res_eval_cvae_5min_dualmask finished cleanly (exit $rc)" >> "$LOG"
      exit 0
    fi
  done
  sleep 120
done
