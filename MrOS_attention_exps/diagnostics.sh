#!/bin/bash
set -eu
source env.sh
PY="${TORCH_PY:-python3}"
while [[ ! -s sensitivity/ClinicalFast_seed2026/checkpoints.csv ]]; do sleep 3; done
for i in {0..3}; do CUDA_VISIBLE_DEVICES=$i PYTHONPATH='' "$PY" -u explain.py "$i" >logs/explain$i.log 2>&1 & done
wait
