from pathlib import Path
import pandas as pd,json
from openpyxl.styles import Font,PatternFill
D=Path('survival_outputs/attention_hpo')
F=D.parent/'attention_finetuned'
scores=['binary_auc','harrell_c','uno_c','dynamic_auc','average_precision','brier10','train_harrell_c']
runs=[];curves=[]
for r in ['t023','t023_s123','t023_s2026']:
 cfg=json.loads((F/r/'config.json').read_text())
 assert cfg==json.loads((D/r/'config.json').read_text())
 for i in range(4):
  fields=['SubjectID','Dataset','event','time']
  pd.testing.assert_frame_equal(*[pd.read_csv(p/r/f'fold{i}.csv')[fields] for p in (D,F)])
  curves.append(pd.read_csv(F/r/f'curve{i}.csv').assign(fold=i,seed=cfg['seed']))
 for enc,p in [('Frozen',D),('Fine-tuned',F)]:
  runs.append(pd.read_csv(p/r/'metrics.csv').assign(encoder=enc,seed=cfg['seed']))
allm=pd.concat(runs)
fold=allm.groupby(['encoder','validation_fold'])[scores].mean()
summ=fold.groupby('encoder').agg(['mean','std'])
delta=100*(fold.loc['Fine-tuned']-fold.loc['Frozen'])
summ.columns=['_'.join(k) for k in summ.columns]
print(summ.T.round(5),delta.round(3).to_string(),sep='\n')
print(allm.groupby(['encoder','seed'])[scores[:2]].mean())
summary=summ.T.reset_index(names='Metric')
notes=['Trial 23 only. Outer validation selected checkpoints and scored them. No independent test.',
'Summary averages seeds within fold, then reports mean and sample SD across four folds. Fraction scale.',
'Binary AUROC and average precision use 2549 MrOS-CNN participants. Survival metrics use 3654 MrOS-Full participants.',
'Paired differences in percentage points are fine-tuned minus frozen. For Brier score lower is better.',
'One fine-tuning seed (3468059), one supervised epoch per split, then frozen during attention training.',
'Attention seeds 42, 123, 2026. Binary AUROC patience 12, 100 epochs maximum. No inner CV or new HPO.',
'Same ten separate embeddings. Trial 23 hyperparameters were previously selected on frozen BYOL.',
'Importance shows mean percentage point drop after shuffling each variable, 100 repeats per fold and seed.']
tables={'Summary':summary,'Paired delta pp':delta.reset_index(),'Fold averages':fold.reset_index(),'All runs':allm,'Methods':pd.DataFrame({'Details':notes}),'Settings':pd.DataFrame(list(cfg.items())[:-1],columns=['Parameter','Value']),'Fine-tuned curves':pd.concat(curves)}
if (F/'importance/ranking.csv').exists():
 tables['Clinical importance']=pd.concat([pd.read_csv(p/'importance/ranking.csv').assign(encoder=enc) for enc,p in [('Fine-tuned',F),('Frozen',D)]])
with pd.ExcelWriter(F/'comparison.xlsx',engine='openpyxl') as w:
 for name,tab in tables.items():
  tab.to_excel(w,sheet_name=name,index=False)
  s=w.sheets[name];s.freeze_panes='B2'
  for cell in s[1]:
   cell.font=Font(color='FFFFFF',bold=True);cell.fill=PatternFill('solid',fgColor='163552')
   s.column_dimensions[cell.column_letter].width=140 if name=='Methods' else 35 if cell.column==1 or cell.value=='role' else max(17,len(cell.value)+4)
  for row in s.iter_rows(min_row=2):
   for c in row:
    if isinstance(c.value,float):c.number_format='0.00000'
