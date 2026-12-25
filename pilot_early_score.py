from pathlib import Path
import pandas as pd,numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
from sksurv.metrics import concordance_index_censored,concordance_index_ipcw,cumulative_dynamic_auc,brier_score
from sksurv.util import Surv
D=Path('survival_outputs/attention_early')
x=pd.concat([pd.read_csv(D/f'fold{i}.csv') for i in range(4)],ignore_index=True)
ref=pd.read_csv(D.parent/'figures_en/oof.csv')
d=x.merge(ref[['SubjectID','Dataset','IF10SQ1','TimeToFrax','cnn']],on=['SubjectID','Dataset'],validate='one_to_one')
assert len(d)==len(x)==3654 and d.cnn.sum()==2549 and d.event.sum()==d.loc[d.cnn,'event'].sum()==92
assert d.event.eq(d.IF10SQ1).all() and d.time.eq(d.TimeToFrax.clip(upper=3653)).all()
y=Surv.from_arrays(d.event.astype(bool),d.time)
rows=[]
for i in range(4):
 test=d.Dataset.eq(i).values
 a,b=y[~test],y[test]
 r=d.loc[test,'log_hazard'].values
 s=d[test&d.cnn]
 rows.append(dict(validation_fold=i,training=','.join(str(k) for k in range(4) if k!=i),gpu=i,n_train=len(a),train_events=a['event'].sum(),n_validation=len(b),validation_events=b['event'].sum(),binary_n=len(s),binary_auc=roc_auc_score(s.event,s.log_hazard),average_precision=average_precision_score(s.event,s.log_hazard),harrell_c=concordance_index_censored(b['event'],b['time'],r)[0],uno_c=concordance_index_ipcw(a,b,r,tau=3653)[0],dynamic_auc=cumulative_dynamic_auc(a,b,r,[3652.5])[0][0],brier10=brier_score(a,b,1-d.loc[test,'risk10'].values,[3652.5])[1][0]))
m=pd.DataFrame(rows)
for i in range(4):
 g=np.load(D/f"traincheck{i}.npz")
 m.loc[i,"train_harrell_c"]=concordance_index_censored(g["event"],g["time"],g["score"])[0]
summary=m.iloc[:,8:].agg(['mean','std']).T
curves=[]
for i in range(4):
 a=pd.read_csv(D/f'curve{i}.csv')
 assert abs(a.outer_binary_auc.max()-m.loc[i,'binary_auc'])<1e-8
 m.loc[i,'selected_epoch']=a.outer_binary_auc.idxmax()+1
 m.loc[i,'stopped_epoch']=len(a)
 curves.append(a.assign(fold=i))
m['role']='Outer validation used for selection'
print(m.round(4).to_string(index=False));print(summary)
m.to_csv(D/'metrics.csv',index=False)
summary.to_csv(D/'summary.csv')
d[x.columns.tolist()+['cnn']].to_csv(D/'oof.csv',index=False)
with pd.ExcelWriter(D/'pilot.xlsx',engine='openpyxl') as w:
 summary.to_excel(w,sheet_name='Validation only',index_label='Metric')
 m.to_excel(w,sheet_name='Outer folds',index=False)
 pd.concat(curves).to_excel(w,sheet_name='Learning curves',index=False)
 for sh in w.book:
  sh.freeze_panes='B2'
  for col in sh.columns:
   sh.column_dimensions[col[0].column_letter].width=max(13,len(str(col[0].value))+4)
   for c in col[1:]:
    if isinstance(c.value,float):c.number_format='0.0000'
