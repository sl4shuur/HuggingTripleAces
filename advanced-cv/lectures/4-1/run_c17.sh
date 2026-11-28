#!/bin/bash
# Resume of run_full.sh from the CAMELYON17 stage (C16 is already done), GPU 0 only.
set -u
cd "$(dirname "$0")"
PY=../../.venv/bin/python
ENC=resnet50,uni
export CUDA_VISIBLE_DEVICES=0
echo "=== extract camelyon17 (resume) $(date)"
$PY extract_features.py --dataset camelyon17 --encoders $ENC --stream
echo "=== extract camelyon17, retry failed slides $(date)"
$PY extract_features.py --dataset camelyon17 --encoders $ENC --stream
echo "=== train c17, c17_stage $(date)"
$PY experiments.py --gpu 0 --tasks c17,c17_stage --encoders $ENC > train_c17.log 2>&1
$PY experiments.py --aggregate > /dev/null
echo "=== all done $(date)"
