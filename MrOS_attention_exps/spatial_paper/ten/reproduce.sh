#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mkdir -p ten/out ten/logs
test -s ten/plan.json
if [[ ${1:-} == --resume ]]; then
 bash ten/run encoder
 bash ten/run refit
fi
source ten/env
for enc in Frozen Cox; do
 python3 ten/metrics.py "$enc"
 python3 ten/bootstrap.py "$enc"
done
python3 ten/report.py >ten/out/stats.log
python3 ten/pr.py
python3 ten/check.py | tee ten/out/audit.txt
python3 ten/paper.py
