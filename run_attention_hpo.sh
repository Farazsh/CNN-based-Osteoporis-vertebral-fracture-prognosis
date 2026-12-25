#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
D=survival_outputs/attention_hpo
export TORCH_PY="${TORCH_PY:-python3}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
mkdir -p "$D"
exec 9>"$D/lock"
flock -n 9 || exit 1
[[ -f $D/started ]] || date +%s >"$D/started"
deadline=$(( $(cat "$D/started") + 27900 ))
check(){
 { date; cat "$D/status.txt" 2>/dev/null || true
   nvidia-smi --query-gpu=index,memory.used,utilization.gpu,temperature.gpu --format=csv || true
   df -h . | tail -1
   if [[ -f $D/results.xlsx ]]; then unzip -tq "$D/results.xlsx" || echo 'Workbook check failed'; fi
 } >>"$D/monitor.log" 2>&1
}
next=0
for attempt in {1..6}; do
 [[ ! -f $D/DONE ]] || exit 0
 (( $(date +%s)<deadline )) || break
 setsid python3 -u attention_search.py >>"$D/search.log" 2>&1 &
 pid=$!
 while kill -0 "$pid" 2>/dev/null; do
  now=$(date +%s)
  if (( now>=next )); then check; next=$((now+1800)); fi
  if (( now>=deadline || now-$(stat -c %Y "$D/search.log")>1200 )); then
   echo "$(date) Deadline or stalled search. Stopping own process group." >>"$D/monitor.log"
   kill -TERM -- "-$pid" 2>/dev/null || true
   sleep 5
   kill -KILL -- "-$pid" 2>/dev/null || true
   break
  fi
  sleep 15
 done
 wait "$pid" || true
 check
 [[ ! -f $D/DONE ]] || exit 0
 echo "$(date) restarting after attempt $attempt" >>"$D/monitor.log"
 sleep 30
done
echo "Stopped before completion. Check search.log and monitor.log" >"$D/status.txt"
