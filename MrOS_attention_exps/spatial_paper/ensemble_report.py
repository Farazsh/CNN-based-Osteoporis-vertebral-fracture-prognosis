from pathlib import Path
import pandas as pd,numpy as np,json
from openpyxl.styles import Font,PatternFill
root=Path('ensemble')
allrows=[];choices=[];audit=[]
for p in sorted(root.glob('outer*/*')):
 model,s=p.name.split('_');fold=int(p.parent.name[-1])
 idx=dict(Model=model,Fold=fold,Seed=int(s))
 d=pd.read_csv(p/'refit/metrics.csv')
 a=json.loads((p/'refit/selection.json').read_text())
 for v,r in zip(sorted(set(range(4))-{fold}),a['inner']):choices.append(dict(**idx,Inner=v,Selected=a['chosen'],**r))
 for q in p.glob('*/done.json'):audit.append(dict(**idx,Run=q.parent.name,**json.loads(q.read_text())))
 allrows.append(d.assign(**idx,Folder=str(p/'refit')))
d=pd.concat(allrows,ignore_index=True)
assert len(d)==924 and len(audit)==336 and max(r['error'] for r in audit)==0
d[['AUC','C']]*=100
keys=['Model','Fold','Seed']
d=d.merge(d[d.Method=='Single'][keys+['AUC','C']],on=keys,suffixes=['','_single'])
for k in ['AUC','C']:d[k+'_delta']=d[k]-d[k+'_single']
d=d[keys+[k for k in d if k not in keys]]
g=d.groupby(['Model','Method','Fold'],sort=False)
f=g[['AUC','C','AUC_delta','C_delta']].mean().join(g.AUC.std().rename('Seed_SD')).reset_index()
t=f.groupby(['Model','Method'],sort=False).agg(AUC=('AUC','mean'),Fold_SD=('AUC','std'),C=('C','mean'),C_SD=('C','std'),AUC_delta=('AUC_delta','mean'),C_delta=('C_delta','mean'),Seed_SD=('Seed_SD','mean'),Wins=('AUC_delta',lambda x:(x>0).sum())).reset_index()
print(t.pivot(index='Method',columns='Model',values='AUC').round(3))
print(t[t.Model=='Free'].round(3).to_string(index=False))
note="""Frozen BYOL Layer 3 | 4 outer folds x 3 seeds x 7 architectures. All 336 original checkpoints reproduced exactly on validation predictions.
Free = anchored cross-attention. Heads = two-head anchored. Image = image-only attention. MIL = image attention plus linear clinical term.
Standard = conventional cross-attention. TwoImage and TwoStandard use two heads.
AUC = 10-year binary AUROC on MrOS-CNN (2549). C = Harrell concordance on MrOS-Full (3654, 92 events). Both in percent except Inner raw fractions.
Summary averages seeds per fold then folds. SD is sample SD across four fold means. Seed_SD averages within-fold SD. Wins counts improved folds.
E = median of 3 inner best AUROC epochs per model, seed and outer fold. Single uses E. Fixed20 uses epoch 20. Last uses ceil(1.5E).
Wide averages Cox log risks over [round(2E/3),ceil(1.5E)]. Centered uses [round(.75E),ceil(1.25E)]. Start at least 1.
Trailing averages [round(.5E),E]. Late averages [E,ceil(1.5E)]. All endpoints inclusive.
InnerChoice maximizes mean inner AUROC over those four windows using common E. Ties favor first listed. No outer tuning.
SWA averages weights over Wide with original constant AdamW LR. EMA80 and EMA90 start at first Wide checkpoint with decay .8 and .9 per epoch.
Intervals use 2000 paired participant resamples within fold with fixed predictions and equal seed and fold weights. No multiplicity correction.
Delta in percentage points relative to Single within architecture unless indicated. Exploratory analysis after previous development on these folds.
Replay with bash ensemble.sh from spatial_paper. Epoch checkpoints, predictions, logs and selection details under ensemble/outer*/model_seed/.""".splitlines()
(root/'README.txt').write_text('\n'.join(note))
with pd.ExcelWriter(root/'Checkpoint_ensembles.xlsx',engine='openpyxl') as w:
 for name,x in [('Summary',t),('Intervals',pd.read_csv(root/'intervals.csv')),('Folds',f),('Runs',d),('Inner',pd.DataFrame(choices)),('Replay',pd.DataFrame(audit)),('Guide',pd.DataFrame({'Methods and interpretation':note}))]:
  x.to_csv(root/(name+'.csv'),index=False)
  x.to_excel(w,sheet_name=name,index=False)
  ws=w.sheets[name];ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:
   h=col[0];h.font=Font(color='FFFFFF',bold=True);h.fill=PatternFill('solid',fgColor='15516D')
   ws.column_dimensions[h.column_letter].width=175 if name=='Guide' else max(13,min(54,max(len(str(c.value)) for c in col)+3))
   for cell in col[1:]:
    if isinstance(cell.value,float):cell.number_format='0.0000'
