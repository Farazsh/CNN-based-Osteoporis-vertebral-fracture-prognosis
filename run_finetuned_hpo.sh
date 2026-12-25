#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
D=survival_outputs/attention_hpo
H=survival_outputs/attention_finetuned_hpo
mkdir -p "$H"
PY="${TORCH_PY:-python3}"
for i in {0..3}; do
 if [[ ! -f $H/cache$i/verified.json ]]; then
  CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=1 "$PY" finetuned_layer2.py "$i" >"$H/extract$i.log" 2>&1 &
 fi
done
wait
python3 - <<'PY'
import json
from pathlib import Path
for i in range(4):
 paths=[Path('survival_outputs')/folder/f'cache{i}' for folder in ['attention_finetuned_hpo','attention_finetuned']]
 a,b=[json.loads((p/'verified.json').read_text()) for p in paths]
 assert a['checkpoint']==b['checkpoint'] and a['fold']==b['fold']==i
 for c,p in zip([a,b],paths):
  assert c['training_overlap']==0 and c['relative_error']<.002 and c['n_patches']==7155
  assert len(list(p.glob('part*.npy')))==4
PY
for run in t000 t001; do mkdir -p "$H/$run"; cp "$D/$run/config.json" "$H/$run/"; done
sed -e '/^cache_dir=/d' -e '/^fold=int/a cache_dir=(D.parent if grid==6 else D.parent.parent/"attention_finetuned")/f"cache{fold}"\nassert json.loads((cache_dir/"verified.json").read_text())["fold"]==fold' hpo_fold.py >"$H/train.py"
sed -e 's@attention_hpo@attention_finetuned_hpo@g' -e "s@'hpo_fold.py'@str(D/'train.py')@" -e 's/Frozen BYOL/Fold-specific fine-tuned BYOL seed 3468059/' attention_search.py >"$H/search.py"
sed -e 's@^cd .*@cd "$PWD"@' -e "s@^D=.*@D=$H@" -e 's@export PYTHONPATH=.*@export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1@' -e 's@attention_search.py@"$D/search.py"@' run_attention_hpo.sh >"$H/supervise.sh"
exec bash "$H/supervise.sh"
