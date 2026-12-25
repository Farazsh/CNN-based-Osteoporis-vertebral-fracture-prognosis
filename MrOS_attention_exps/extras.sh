#!/bin/bash
set -eu
source env.sh
PY="${TORCH_PY:-python3}"
while [[ ! -f TRAINED.txt ]]; do sleep 3; done
python3 - <<'PY'
from pathlib import Path
import json
for seed in [42,123,2026]:
 p=Path('sensitivity')/f'ClinicalFast_seed{seed}'
 p.mkdir(exist_ok=True,parents=True)
 cfg=json.loads(Path(f'matched/A01_seed{seed}/config.json').read_text())
 cfg['lr']=0.03
 (p/'config.json').write_text(json.dumps(cfg,indent=2))
PY
pids=()
for i in {0..3}; do
 CUDA_VISIBLE_DEVICES=$i PYTHONPATH='' "$PY" -u sensitivity.py "$i" >logs/sensitivity$i.log 2>&1 &
 pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
python3 - <<'PY'
from audit import check,Path,pd
from charts import chart
for p in Path('sensitivity').glob('Clinical*'):
 check(p);chart(p)
PY
