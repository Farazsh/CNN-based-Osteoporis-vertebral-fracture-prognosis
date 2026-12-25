#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
D=survival_outputs/attention_hpo
H=survival_outputs/attention_cox_hpo
mkdir -p "$H"
PY="${TORCH_PY:-python3}"
for i in {0..3}; do
 if [[ ! -s $H/cache$i/verified.json ]]; then
 CUDA_VISIBLE_DEVICES=$i OMP_NUM_THREADS=1 "$PY" extract_cox_attention.py "$i" >"$H/extract$i.log" 2>&1 &
 fi
done
wait
for i in {0..3}; do test -s "$H/cache$i/verified.json"; done
for run in t000 t001; do mkdir -p "$H/$run"; cp "$D/$run/config.json" "$H/$run/"; done
sed -e '/^cache_dir=/d' -e '/^fold=int/a cache_dir=D.parent/f"cache{fold}"/("layer"+str(cfg["layer"]))\nassert json.loads((cache_dir.parent/"verified.json").read_text())["fold"]==fold' hpo_fold.py >"$H/train.py"
sed -e 's@attention_hpo@attention_cox_hpo@g' -e "s@'hpo_fold.py'@str(D/'train.py')@" -e 's/Frozen BYOL/Fold-specific Cox full10, fixed during attention training/' attention_search.py >"$H/search.py"
sed -e 's@^cd .*@cd "$PWD"@' -e "s@^D=.*@D=$H@" -e 's@export PYTHONPATH=.*@export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1@' -e 's@attention_search.py@"$D/search.py"@' run_attention_hpo.sh >"$H/supervise.sh"
exec bash "$H/supervise.sh"
