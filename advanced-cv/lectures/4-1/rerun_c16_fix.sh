#!/bin/bash
# Rerun ASMIL and CAR-MIL on CAMELYON16 with the corrected implementations, after the main C16 training finishes.
cd "$(dirname "$0")"
while kill -0 1152239 2>/dev/null; do sleep 60; done
echo "=== rerun asmil, carmil (c16) $(date)"
rm -f results/runs/c16_*_asmil_s* results/runs/c16_*_carmil_s*
CUDA_VISIBLE_DEVICES=0 ../../.venv/bin/python experiments.py --gpu 0 --tasks c16 --encoders resnet50,uni --models asmil,carmil
echo "=== rerun done $(date)"
