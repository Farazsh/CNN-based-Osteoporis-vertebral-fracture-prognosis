"""Additional clinical-only optimization check. Does not change the main ablations."""
import json
from pathlib import Path
from worker import train,Cohort
import sys
fold=int(sys.argv[1]);cohort=Cohort(fold)
for seed in [42,123,2026]:
 name=f'A01_seed{seed}'
 path=Path('sensitivity')/name.replace('A01','ClinicalFast')
 train(cohort,fold,path)
