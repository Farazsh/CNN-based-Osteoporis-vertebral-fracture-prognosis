from pathlib import Path
import pandas as pd,numpy as np,json
out=Path('../../survival_outputs/attention_cox_hpo')
a=[]
for seed in [42,123,2026]:
 orig=pd.read_csv(out/('t020' if seed==42 else f't020_s{seed}')/'metrics.csv')
 replay=pd.read_csv(f'Patient/C00_S{seed}/checkpoints.csv')
 assert np.array_equal(orig.selected_epoch,replay.best_epoch)
 for f in range(4):
  a.append(dict(seed=seed,fold=f,epoch=orig.selected_epoch[f],previous_auc=orig.binary_auc[f],retrained_auc=replay.val_auc[f],previous_c=orig.harrell_c[f],retrained_c=replay.val_c[f]))
pd.DataFrame(a).to_csv('reproduction.csv',index=False)
a=pd.concat(pd.read_csv(p) for p in Path('diagnostics').glob('importance*.csv'))
assert len(a)==12000
f=a.groupby(['variable','fold'])[['AUROC_drop_pp','C_drop_pp']].mean()
summ=f.groupby('variable').mean().join(f.groupby('variable').std().add_suffix('_SD')).sort_values('AUROC_drop_pp',ascending=False)
summ.to_csv('importance.csv')
print(summ.round(3))
diagnostic=[]
for name,folder,s in [('Frozen A6','../conditioning',0),('Cox A6','.',12),('Cox Trial 20','.',0)]:
 d=pd.DataFrame([json.loads(f.read_text()) for f in (Path(folder)/'diagnostics').glob(f'C{s:02}_*.json')])
 assert len(d)==12
 mat=pd.read_csv(Path(folder)/'comparisons.csv')
 mat=mat[mat.design==('Frozen settings' if s==12 else 'Matched')].set_index('variant')
 diagnostic.append(dict(model=name,auc_pct=mat.loc['Patient','auc'],c_pct=mat.loc['Patient','c'],interaction_variance_pct=d.interaction_variance_pct.mean(),attention_TV=d.attention_TV.mean(),query_swap_auc_drop_pp=mat.loc['Patient','auc']-100*d.shuffle_auc.mean(),query_swap_c_drop_pp=mat.loc['Patient','c']-100*d.shuffle_c.mean(),interaction_auc_gain_pp=mat.loc['additive','auc_gain_pp'],interaction_c_gain_pp=mat.loc['additive','c_gain_pp']))
from sklearn.metrics import roc_auc_score
from sksurv.metrics import concordance_index_censored
rows=[]
for f in sorted(Path('factorial').glob('C00_*.json')):
 r=json.loads(f.read_text())
 v=np.load(f"factorial/Frozen_S{r['seed']}/fold{r['fold']}/validation.npz",allow_pickle=True)
 z=np.load(f.with_suffix('.npz'))
 m=v['cnn'].astype(bool);e=v['e'].astype(bool)
 def metrics(x):return np.array([roc_auc_score(e[m],x[m]),concordance_index_censored(e,v['t'],x)[0]])*100
 b=metrics(z['full'])
 rows.append([*b,r['interaction_variance_pct'],r['attention_TV'],*(b-100*np.array([r['shuffle_auc'],r['shuffle_c']])),*(b-metrics(z['additive']))])
assert len(rows)==12
diagnostic.append(dict(zip(diagnostic[0],['Frozen Trial 20',*np.mean(rows,axis=0)])))
pd.DataFrame(diagnostic).to_csv('encoder_summary.csv',index=False)
print(pd.DataFrame(diagnostic).round(3).to_string(index=False))
