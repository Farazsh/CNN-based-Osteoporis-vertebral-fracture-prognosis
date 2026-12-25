"""Validate completed matched-budget searches and compare their selected models."""
import json
from pathlib import Path
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
B=Path('survival_outputs')
H=B/'attention_finetuned_hpo'
D=B/'attention_hpo'
F=B/'attention_finetuned'
metrics=['binary_auc','harrell_c','uno_c','dynamic_auc','average_precision','brier10','train_harrell_c']
def select(base):
 a=pd.read_csv(base/'ranking.csv')
 assert len(a)==30 and len(a[a.seed==42])==24
 assert len(list(base.glob('t*/fold*.pt')))==120
 assert load_workbook(base/'results.xlsx',read_only=True)['Fold metrics'].max_row==121
 return a[a.seed==42].nlargest(1,'objective').iloc[0]['config']
winner=select(H)
frozen=select(D)
assert frozen=='t023'
runs=[];options=[];ref={}
for desc,base,cid in [('Frozen tuned',D,frozen),('Fine-tuned transferred',F,frozen),('Fine-tuned tuned',H,winner)]:
 for seed in [42,123,2026]:
  path=base/(cid if seed==42 else f'{cid}_s{seed}')
  cfg=json.loads((path/'config.json').read_text())
  assert cfg.pop('seed')==seed
  if seed==42:options.append(dict(model=desc,trial=cid,**cfg))
  else:assert options[-1]==dict(model=desc,trial=cid,**cfg)
  m=pd.read_csv(path/'metrics.csv')
  for i in range(4):
   cols=['SubjectID','event','time','Dataset']
   x=pd.read_csv(path/f'fold{i}.csv')[cols]
   pd.testing.assert_frame_equal(ref.setdefault(i,x),x)
  runs.append(m.assign(model=desc,seed=seed))
a=pd.concat(runs)
f=a.groupby(['model','validation_fold'])[metrics].mean()
p=f.groupby('model').agg(['mean','std'])
p.columns=['_'.join(k) for k in p.columns]
print(p.T.round(6))
print(options[-1])
seeds=a.groupby(['model','seed'])[metrics].mean()
print(seeds.iloc[:,:2])
delta=f.loc['Fine-tuned tuned']-f.loc['Frozen tuned']
print(delta.iloc[:,:2])
notes=['Exploratory comparison. Validation folds were reused for checkpoint selection and optimization.',
 'Search winner selected by seed 42 objective. Seeds 123 and 2026 assess sensitivity after selection.',
 'Summary averages attention seeds per fold then reports four-fold mean and sample SD (fractions).',
 'Transferred uses frozen Trial 23 settings with the fine-tuned encoder. Tuned uses a separate 24-trial search.',
 'Fine-tuning used one encoder seed 3468059, one epoch per split, with no validation IDs in encoder training.',
 'Differences are fine-tuned tuned minus frozen tuned in fractions. Lower Brier score is better.',
 'Binary AUROC and average precision use MrOS-CNN (2549). Survival metrics use MrOS-Full (3654).']
with pd.ExcelWriter(H/'comparison.xlsx',engine='openpyxl') as w:
 for name,t in [('Summary',p.T.reset_index(names='Metric')),('Methods',pd.DataFrame({'Definitions':notes})),('Settings',pd.DataFrame(options)),('By seed',seeds.reset_index()),('By fold',f.reset_index()),('Paired differences',delta.reset_index()),('Runs',a)]:
  t.to_excel(w,sheet_name=name,index=False)
  s=w.sheets[name];s.freeze_panes='B2'
  for cell in s[1]:
   cell.font=Font(color='FFFFFF',bold=True);cell.fill=PatternFill('solid',fgColor='183554')
   s.column_dimensions[cell.column_letter].width=132 if name=='Methods' else 36 if cell.column==1 or cell.value in ('role','model') else max(16,len(cell.value)+4)
  for row in s.iter_rows(min_row=2):
   for c in row:
    if isinstance(c.value,float):c.number_format='0.000000'
