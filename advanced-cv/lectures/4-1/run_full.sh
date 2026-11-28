#!/bin/bash
# Full pipeline on GPU 0: stream + extract CAMELYON16, train its MIL models while CAMELYON17 is extracted, then CAMELYON17.
set -u
cd "$(dirname "$0")"
PY=../../.venv/bin/python
ENC=resnet50,uni
export CUDA_VISIBLE_DEVICES=0
echo "=== extract camelyon16 $(date)"
$PY extract_features.py --dataset camelyon16 --encoders $ENC --stream
echo "=== extract camelyon16, retry failed slides $(date)"
$PY extract_features.py --dataset camelyon16 --encoders $ENC --stream
echo "=== train c16 (background) $(date)"
$PY experiments.py --gpu 0 --tasks c16 --encoders $ENC > train_c16.log 2>&1 &
echo "=== extract camelyon17 $(date)"
$PY extract_features.py --dataset camelyon17 --encoders $ENC --stream
echo "=== extract camelyon17, retry failed slides $(date)"
$PY extract_features.py --dataset camelyon17 --encoders $ENC --stream
wait
echo "=== train c17, c17_stage $(date)"
$PY experiments.py --gpu 0 --tasks c17,c17_stage --encoders $ENC > train_c17.log 2>&1
$PY experiments.py --aggregate > /dev/null
echo "=== all done $(date)"
