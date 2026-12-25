#!/bin/bash
set -eu
cd "$(dirname "$0")"
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
PY="${TORCH_PY:-python3}"
D=survival_outputs/attention_hpo
F=survival_outputs/attention_finetuned
mkdir -p "$F/importance"
four(){
 local ids=()
 for i in {0..3}; do
   CUDA_VISIBLE_DEVICES=$i "$PY" "$1" "$i" "$2" >"$2/$3$i.log" 2>&1 &
   ids+=($!)
 done
 for pid in "${ids[@]}"; do wait "$pid"; done
}
if [[ $(find "$F" -name verified.json|wc -l) != 4 ]]; then
 for i in {0..3}; do CUDA_VISIBLE_DEVICES=$i "$PY" finetuned_spatial.py "$i" >"$F/extract$i.log" 2>&1 & done
 wait
fi
# Reuse the pilot code, substituting only the spatial cache and output paths.
for src in hpo_fold clinical_importance; do
 sed -e 's@attention_hpo/t023@attention_finetuned/t023@' -e '/^fold=int/a cache_dir=D.parent/f"cache{fold}"\nassert json.loads((cache_dir/"verified.json").read_text())["fold"]==fold' "$src.py" > "$F/$src.py"
done
for run in t023 t023_s123 t023_s2026; do
 mkdir -p "$F/$run"
 cp "$D/$run/config.json" "$F/$run/"
 four "$F/hpo_fold.py" "$F/$run" train
 python3 -c "from hpo_metrics import *; print(evaluate(Path('$F/$run')).mean(numeric_only=True))"
done
four "$F/clinical_importance.py" "$F/importance" gpu
sed 's@attention_hpo/importance@attention_finetuned/importance@' importance_report.py >"$F/importance_report.py"
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python3 "$F/importance_report.py"
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python3 compare_finetuned_attention.py
