#!/bin/bash
set -euo pipefail
umask 077
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 inventory.py > inventory.txt
bash go stage.py pilot Standard Anchor Free Strong
bash go stage.py benchmark Global Image MIL Constant Gated FiLM Pooled
bash go stage.py ablate Joint NoPosition NoDirect Drop Heads Shuffle
bash go stage.py scale TwoStandard TwoImage L2 Multi
python3 verify.py pilot benchmark ablate scale
for p in cross spatial occlude extra;do bash go "$p.py" "$p";done
bash go stress.py stress
python3 fixed.py
bash go internal.py nested
for p in cross spatial occlude extra;do bash go "inner_$p.py" "repeat_$p";done
bash analyze.sh
python3 surv.py
python3 aggregate.py
python3 appendix.py
python3 workbook.py
python3 paper.py
