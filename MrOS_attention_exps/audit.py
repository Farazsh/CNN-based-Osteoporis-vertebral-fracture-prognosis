"""Recompute predictions' metrics independently. Save one audit row per selected state."""
from pathlib import Path
import numpy as np,pandas as pd,json,time,sys
from sklearn.metrics import roc_auc_score,average_precision_score
from sksurv.metrics import concordance_index_censored,concordance_index_ipcw,cumulative_dynamic_auc,brier_score
from sksurv.util import Surv
ref=pd.read_csv('../survival_outputs/figures_en/oof.csv').set_index('SubjectID')
y=Surv.from_arrays(ref.IF10SQ1.astype(bool),ref.TimeToFrax.clip(upper=3653))
def check(p):
 cfg=json.loads((p/'config.json').read_text())
 arch=f"A{cfg.pop('arch'):02d}"
 summary=[];scenarios=[]
 for i in range(4):
  f=p/f'fold{i}'
  r=json.loads((f/'metrics.json').read_text())
  a=pd.read_csv(f/'epochs.csv')
  j=r['best_epoch']-1
  assert j==a.val_auc.idxmax() and np.isfinite(a.values).all() and len(a)==min(100,j+13)
  assert (a.step==a.epoch).all() and r['replay_max_error']<1e-6
  for k in ['train_loss','val_loss','train_auc','val_auc','train_c','val_c']:
   assert abs(r[k]-a[k].iloc[j])<1e-7
  z=np.load(f/'validation.npz')
  ids=z['ids'];t=z['t'];e=z['e'];b=z['cnn'];s=z['z']
  u=ref.loc[ids]
  assert u.index.is_unique and (u.Dataset==i).all() and len(u)==(ref.Dataset==i).sum()
  assert np.array_equal(e,u.IF10SQ1) and np.array_equal(t,u.TimeToFrax.clip(upper=3653)) and np.array_equal(b,u.cnn)
  fit=y[ref.Dataset!=i];va=Surv.from_arrays(e,t)
  both=z['levels'].all(1)
  common=dict(phase=p.parent.name,architecture=arch,configuration=p.name,seed=cfg['seed'],fold=i)
  for key,sel,risk in [('Original',np.ones(len(t),bool),s),('Pair',both,s),('L1 only',both,z['L1']),('L2 only',both,z['L2']),('Natural single',~both,s)]:
   cnn=b&sel
   auc=roc_auc_score(e[cnn],risk[cnn]) if len(set(e[cnn]))==2 else np.nan
   c=concordance_index_censored(e[sel],t[sel],risk[sel])[0] if e[sel].any() else np.nan
   if key=='Original':assert abs(auc-r['val_auc'])<1e-7 and abs(c-r['val_c'])<1e-7
   scenarios.append(dict(**common,availability=key,n=sel.sum(),events=e[sel].sum(),binary_n=cnn.sum(),binary_auc=auc,harrell_c=c))
  summary.append(dict(**common,best_epoch=r.pop('best_epoch'),val_auc=r.pop('val_auc'),val_c=r.pop('val_c'),
   val_ap=average_precision_score(e[b],s[b]),uno_c=concordance_index_ipcw(fit,va,s,tau=3653)[0],
   dynamic_auc=cumulative_dynamic_auc(fit,va,s,[3652.5])[0][0],brier10=brier_score(fit,va,1-z['risk'],[3652.5])[1][0],
   train_auc=r.pop('train_auc'),train_c=r.pop('train_c'),train_loss=r.pop('train_loss'),val_loss=r.pop('val_loss'),
   development=','.join(str(k) for k in range(4) if k!=i),**{k:v for k,v in cfg.items() if k!='seed'},**r,
   checkpoint=str(f/'best.pt'),curves=str(p/'learning_curves.png'),epoch_log=str(f/'epochs.csv')))
 m=pd.DataFrame(summary)
 assert m.val_n.sum()==3654 and m.binary_n.sum()==2549 and m.val_events.sum()==92
 pd.DataFrame(scenarios).to_csv(p/'robustness.csv',index=False)
 m.to_csv(p/'audit.tmp',index=False);(p/'audit.tmp').replace(p/'checkpoints.csv')
if __name__=='__main__':
 while True:
  for path in sorted(Path('.').glob('*/*/result.json')):
   if not (path.parent/'checkpoints.csv').exists():
    print(path,flush=True);check(path.parent)
  if len(list(Path('.').glob('*/*/checkpoints.csv')))==97:break
  time.sleep(2)
