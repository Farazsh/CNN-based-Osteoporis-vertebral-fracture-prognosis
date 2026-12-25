"""Audit participant matching and summarize three equal-budget attention searches."""
from pathlib import Path
import json,pandas as pd,numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font,PatternFill
B=Path('survival_outputs')
H=B/'attention_cox_hpo'
base=B/'cox_encoder/full10'
keys=['SubjectID','Dataset','event','time']
metrics=['binary_auc','harrell_c','uno_c','dynamic_auc','average_precision','brier10']
image='Cox full10 alone'
target='Cox + clinical'
def labels(path,i):
 return pd.read_csv(path/f'fold{i}.csv')[keys].sort_values('SubjectID').reset_index(drop=True)
ref=[labels(base,i) for i in range(4)]
runs=[pd.read_csv(base/'metrics.csv').assign(model=image,seed='encoder only',trial='full10')]
options=[]
for model,folder in [('Frozen + clinical','attention_hpo'),('Binary FT + clinical','attention_finetuned_hpo'),(target,H.name)]:
 p=B/folder
 r=pd.read_csv(p/'ranking.csv')
 assert len(r)==30 and len(r[r.seed==42])==24
 assert len(list(p.glob('t*/fold*.pt')))==120
 assert load_workbook(p/'results.xlsx',read_only=True)['Fold metrics'].max_row==121
 win=r[r.seed==42].nlargest(1,'objective').iloc[0]['config']
 for seed in [42,123,2026]:
  path=p/(win if seed==42 else f'{win}_s{seed}')
  cfg=json.loads((path/'config.json').read_text())
  assert cfg.pop('seed')==seed
  if seed==42:options.append(dict(model=model,trial=win,**cfg))
  else:assert options[-1]==dict(model=model,trial=win,**cfg)
  for i in range(4):pd.testing.assert_frame_equal(ref[i],labels(path,i),check_dtype=False)
  runs.append(pd.read_csv(path/'metrics.csv').assign(model=model,seed=seed,trial=win))
a=pd.concat(runs)
f=a.groupby(['model','validation_fold'],sort=False)[metrics].mean()
summary=[]
for name,rows in f.groupby(level=0,sort=False):
 row={'model':name}
 for k in metrics:
  v=rows[k]*(1 if k=='brier10' else 100)
  n=5 if k=='brier10' else 2
  row[k+(' (%)' if n==2 else '')]=f'{v.mean():.{n}f} ± {v.std():.{n}f}'
 summary.append(row)
summary=pd.DataFrame(summary)
s=a.groupby(['model','seed'],sort=False)[metrics].mean()
delta=pd.concat([((f.loc[target]-f.loc[key])*100).reset_index().assign(comparator=key) for key in summary.model if key!=target])
print(summary.to_string(index=False),s.loc[target],options[-1],delta.head(4).to_string(index=False),sep='\n')
notes=['Exploratory four-fold development results. No independent test estimate. Same folds guide early stopping and HPO.',
'Summary shows mean ± sample SD across folds. Within fold, average metrics for attention seeds 42, 123 and 2026.',
'Only the original image-only model uses one encoder seed without an attention module.',
'MrOS-CNN binary AUROC and average precision use 2549 men. Survival metrics use MrOS-Full (3654 men).',
'Full10 had the highest binary AUROC among fully Cox-tuned encoders. Its epochs were selected by Harrell C.',
'Each encoder is fixed during attention training. Layer 2 or 3 spatial tokens, ten separate clinical embeddings.',
'All attention searches used seed 42, 24 TPE trials, 100 epochs maximum, 12-epoch patience on binary AUROC.',
'The equal-weight mean of AUROC and Harrell C selected the winner. Two extra seeds checked the top three.',
'Numeric sheets use fractions except paired changes, which are 100 times Cox + clinical minus comparator.',
'The image-only comparison changes the readout and feature stage too. It cannot isolate the clinical contribution.',
'Binary FT refers to supervised binary fracture fine-tuning. Lower Brier scores are better.']
tables={'Summary':summary,'Methods':pd.DataFrame({'Definitions':notes}),'Best settings':pd.DataFrame(options),'By seed':s.reset_index(),'By fold':f.reset_index(),'Paired changes pp':delta,'Individual runs':a}
with pd.ExcelWriter(H/'comparison.xlsx',engine='openpyxl') as w:
 for title,tab in tables.items():
  tab.to_excel(w,sheet_name=title,index=False)
  sh=w.sheets[title];sh.freeze_panes='B2'
  for cell in sh[1]:
   cell.font=Font(color='FFFFFF',bold=True);cell.fill=PatternFill('solid',fgColor='183554')
   sh.column_dimensions[cell.column_letter].width=141 if title=='Methods' else 38 if cell.value=='role' else max(24,len(cell.value)+4)
  for r in sh.iter_rows(min_row=2):
   for c in r:
    if isinstance(c.value,float):c.number_format='0.000000'
