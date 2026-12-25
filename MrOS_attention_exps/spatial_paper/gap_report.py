from pathlib import Path
import pandas as pd,json,numpy as np
p=Path('fresh/gap')
x=pd.DataFrame(sum([json.loads(f.read_text()) for f in p.glob('*.json')],[]))
assert len(x)==192
d=x.pivot(index=['model','fold','seed','trial','E','method'],columns='group',values=['AUC','C'])
d.columns=['_'.join(k) for k in d.columns]
d=d.reset_index()
for k in ['AUC','C']:d[k+'_gap']=d[k+'_train']-d[k+'_test']
cols=['AUC_train','AUC_test','AUC_gap','C_train','C_test','C_gap']
wide=d[d.method=='wide']
folds=wide.groupby(['model','fold'])[cols].mean()
summ=folds.groupby('model').agg(['mean','std'])
print(folds.round(2).to_string(),summ.round(3).to_string(),d.groupby(['model','method'])[cols].mean().round(2).to_string(),sep='\n')
check=pd.read_csv('fresh/Outer refits.csv')
z=wide.merge(check,on=['model','fold','seed'])
assert len(z)==24
for k in ['AUC','C']:np.testing.assert_allclose(z[k+'_test'],z[k if k=='C' else 'auc'])
inner=[]
for r in pd.read_csv('fresh/Inner fits.csv').itertuples():
 e=np.loadtxt(r.path+'/epochs.csv',delimiter=',',skiprows=1)[11]
 assert e[0]==12
 inner.append([r.model,r.trial,r.fold,r.inner,r.seed,*100*e[[2,5,3,6]]])
i=pd.DataFrame(inner,columns=['model','trial','fold','inner','seed','train_auc','val_auc','train_C','val_C'])
for k in ['auc','C']:i[k+'_gap']=i['train_'+k]-i['val_'+k]
print(i.groupby('model')[i.columns[5:]].mean().round(2).to_string())
print((i.groupby(['trial','model']).auc_gap.mean().unstack().eval('Free>Image')).sum())
with pd.ExcelWriter(p/'Train_test.xlsx',engine='openpyxl') as w:
 for name,t in [('Outer folds',folds.reset_index()),('Wide runs',wide),('Window checks',d),('Inner epoch 12',i),('Protocol',pd.DataFrame({'Notes':['Free = anchored. Image = image-only. Scores in %, gaps in percentage points (train minus held-out).','Wide averages log risks before scoring. Outer test = held-out development fold. No hidden test used.','AUROC on MrOS-CNN, Harrell C on MrOS-Full. Fold scores average three seed metrics.','Start, median E and end are single checkpoints. Inner epoch 12 compares all 12 settings before any stopping.']}))]:
  t.to_excel(w,sheet_name=name,index=False)
  ws=w.sheets[name];ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:
   ws.column_dimensions[col[0].column_letter].width=120 if name=='Protocol' else 16
   for c in col[1:]:
    if isinstance(c.value,float):c.number_format='0.00'
