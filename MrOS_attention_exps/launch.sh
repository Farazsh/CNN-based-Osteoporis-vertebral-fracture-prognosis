#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs
export TORCH_PY="${TORCH_PY:-$(command -v python3)}"
if [[ ! -f TRAINED.txt ]]; then
 tmux has-session -t mros_hier_workers 2>/dev/null || tmux new-session -d -s mros_hier_workers 'bash workers.sh'
 python3 -u search.py >>logs/search.log 2>&1
fi
