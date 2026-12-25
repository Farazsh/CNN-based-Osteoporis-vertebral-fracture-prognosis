#!/bin/bash
cd "$(dirname "$0")"
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${TORCH_PY:-python3}"
mkdir -p logs
for i in {0..3}; do
 (for try in {1..4}; do
   CUDA_VISIBLE_DEVICES=$i "$PY" -u worker.py "$i" >>logs/gpu$i.log 2>&1 && break
   sleep 10
 done) &
done
wait
