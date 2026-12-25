#!/bin/bash
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
mkdir -p residual/{results,enc,logs}
python3 residual/data_gen.py
if [[ $(find residual/enc -name done.json|wc -l) != 4 ]]; then bash go residual/single.py residual/logs/enc; fi
for enc in Frozen Cox; do
 bash residual/run stage "$enc" single
 bash residual/run stage "$enc" pair
done
bash residual/run fit Frozen P1 R0 A1 A2 A3 A4 A5
bash residual/run fit Frozen P2 D B1 B2 B1q B2q R3
bash residual/run fit Frozen P3 B3 B4 B4q B5 Continue R3x
bash residual/run fit Frozen P4 C0 C1 C2 C3 C4 C5 C7 Bshort C6 C7d C7q
bash residual/run replay Frozen final
bash residual/cox.sh
export OPENBLAS_NUM_THREADS=1
python3 residual/audit.py
for enc in Frozen Cox; do python3 residual/evaluate.py "$enc"; done
python3 residual/paired.py
python3 residual/report.py
