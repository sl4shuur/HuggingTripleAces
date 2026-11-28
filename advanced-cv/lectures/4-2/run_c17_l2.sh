#!/bin/bash
# Waits until Lecture 1 has finished CAMELYON17 extraction (its "=== train c17" line), then runs the Lecture 2 C17 grid on GPU 0.
set -u
cd "$(dirname "$0")"
LOG=../4-1/full_run.log
until grep -q "=== train c17, c17_stage" $LOG; do
    pgrep -f run_c17.sh > /dev/null || { echo "Lecture 1 pipeline stopped before C17 extraction finished $(date)"; exit 1; }
    sleep 300
done
echo "=== Lecture 2 c17, c17_stage $(date)"
CUDA_VISIBLE_DEVICES=0 ../../.venv/bin/python experiments.py --gpu 0 --tasks c17,c17_stage
echo "=== Lecture 2 c17 done $(date)"
