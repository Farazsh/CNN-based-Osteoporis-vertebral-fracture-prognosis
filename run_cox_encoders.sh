#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
D=survival_outputs/cox_encoder
mkdir -p "$D"
exec 9>"$D/lock"
flock -n 9 || exit 1
export TORCH_PY="${TORCH_PY:-python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ ! -s $D/source.json || ! -s $D/patches.npy ]]; then "$TORCH_PY" cox_cache.py; fi
# Bootstrap sessions run the same code for the reference pair.
while tmux list-sessions -F '#S' 2>/dev/null | grep -Eq '^cox(bench|next)[0-3]$'; do sleep 3; done
for attempt in {1..4}; do
 [[ ! -f $D/DONE ]] || exit 0
 python3 -u cox_encoder_search.py >>"$D/search.log" 2>&1 &
 pid=$!
 while kill -0 "$pid" 2>/dev/null; do
  { date; tail -2 "$D/search.log"; nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv || true; } >>"$D/monitor.log"
  for i in {1..60}; do kill -0 "$pid" 2>/dev/null || break; sleep 5; done
 done
 wait "$pid" && exit 0
 sleep 15
done
echo 'Stopped. See search.log' >"$D/status.txt"
