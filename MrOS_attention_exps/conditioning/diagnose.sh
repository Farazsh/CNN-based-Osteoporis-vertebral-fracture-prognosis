#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
mkdir -p logs
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${TORCH_PY:-python3}"
while [[ ! -e STOP ]]; do sleep 2; done
for i in {0..3}; do CUDA_VISIBLE_DEVICES=$i "$PY" -u interaction.py $i >logs/test$i.log 2>&1 & done
wait
