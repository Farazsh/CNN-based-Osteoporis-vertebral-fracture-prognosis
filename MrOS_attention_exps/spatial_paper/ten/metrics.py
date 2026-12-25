from pathlib import Path
import numpy as np,pandas as pd,json,sys
from scipy.stats import rankdata,ttest_rel
from sklearn.metrics import roc_auc_score,average_precision_score,precision_recall_curve,auc
from sksurv.metrics import cumulative_dynamic_auc,concordance_index_censored,brier_score
from sksurv.nonparametric import CensoringDistributionEstimator
from sksurv.util import Surv
root=Path('ten');out=root/'out'
cfg=json.loads((root/'plan.json').read_text())
seeds=cfg['seeds'];models=cfg['models'];encs=['Frozen','Cox']
H=[1826.25,3652.5]
metrics=['AUC5','AUC10','C','binary_AUROC','AUPRC']
def evaluate(t,e,b,z,w):
 # Pairwise IPCW concordance for the horizon-specific case/control sets.
 def score(l,r,q):
  v=z[l,None]-z[r][None,:]
  return np.average(((v>1e-8)+.5*(abs(v)<=1e-8)).mean(axis=1),weights=q[l])
 vals=[score(e&(t<=h),t>h,w) for h in H]
 vals.extend([concordance_index_censored(e,t,z)[0],roc_auc_score(e[b],z[b])])
 p,r,_=precision_recall_curve(e[b],z[b]);vals.extend([auc(r,p),average_precision_score(e[b],z[b])])
 return dict(zip(metrics+['AP'],100*np.array(vals)))
def process(enc):
 records=[];foldscores=[];combined=[];seen=set();paths=[]
 for f in range(4):
  folder=root/enc/f'fold{f}'
  scores=[];standard=[];probs=[]
  for s in seeds:
   p=folder/str(s);r=json.loads((p/'done.json').read_text());assert len(r)==6
   if enc=='Cox':
    meta=json.loads((p/'encoder/done.json').read_text())
    assert meta['seed']==s and meta['folds']=='0123'.replace(str(f),'') and len(meta['curve'])==10
   z_seed=[];std_seed=[];risk_seed=[]
   for m,log in zip(models,r):
    a=dict(np.load(p/(m+'.npz')))
    assert (log['model'],log['seed'],log['fold'],log['encoder'])==(m,s,f,enc)
    if m=='Image' and s==seeds[0]:
     ids,t,e,b,ti,tt,ee=[a[k] for k in ['ids','t','e','cnn','train_ids','times','events']]
     assert not seen.intersection(ids) and not set(ti)&set(ids) and len(ids)+len(ti)==3654
     seen.update(ids)
     tr=Surv.from_arrays(ee,tt);va=Surv.from_arrays(e,t)
     w=CensoringDistributionEstimator().fit(tr).predict_ipcw(va)
    for k,target in zip(['ids','t','e','cnn','train_ids','times','events'],[ids,t,e,b,ti,tt,ee]):assert np.array_equal(a[k],target)
    z=a['z'].astype(float);fit=a['fit'].astype(float)
    assert len(a['window'])==log['end']-log['start']+1
    np.testing.assert_allclose(z,a['window'].mean(0),atol=2e-6)
    assert np.isfinite(np.loadtxt(p/f'{m}.csv',skiprows=1,delimiter=',')).all()
    assert (p/f'{m}.pt').stat().st_size>10000
    res=evaluate(t,e,b,z,w)
    np.testing.assert_allclose([res['AUC5'],res['AUC10']],100*cumulative_dynamic_auc(tr,va,z,H)[0],atol=1.e-6)
    np.testing.assert_allclose([res['binary_AUROC'],res['C']],100*np.array([log['outer_auc'],log['outer_c']]),atol=1.e-6)
    rate=np.exp(fit);base=np.array([1/rate[tt>=i].sum() for i in tt[ee]])
    risk=-np.expm1(-np.exp(z[:,None])*((np.array(H)[:,None]>=tt[ee])*base).sum(1))
    bs=brier_score(tr,va,1-risk,H)[1]
    records.append(dict(encoder=enc,model=m,fold=f,seed=s,**res,Brier5=bs[0],Brier10=bs[1],train_AUROC=log['train_auc']*100,train_C=log['train_c']*100,center=log['center'],start=log['start'],end=log['end'],test_n=len(ids),events=e.sum(),path=str(p/f'{m}.npz')))
    z_seed.append(z);std_seed.append((z-fit.mean())/fit.std());risk_seed.append(risk)
   scores.append(z_seed);standard.append(std_seed);probs.append(risk_seed)
  z=np.mean(scores,axis=0);std=np.mean(standard,axis=0);risk=np.mean(probs,axis=0)
  for m,q,R in zip(models,z,risk):
   bs=brier_score(tr,va,1-R,H)[1]
   foldscores.append(dict(encoder=enc,model=m,fold=f,**evaluate(t,e,b,q,w),Brier5=bs[0],Brier10=bs[1],risk5=100*R[:,0].mean(),risk10=100*R[:,1].mean(),n=len(t),events=e.sum()))
  combined.append(dict(t=t,e=e,b=b,w=w,ids=ids,fold=np.full(len(t),f),z=z.T,std=std.T,risk=risk.transpose(1,0,2),individual=np.array(scores).transpose(2,0,1)))
  print(enc,f,'verified',flush=True)
 assert len(seen)==3654 and len(records)==240
 np.savez_compressed(out/f'{enc}_oof.npz',**{k:np.concatenate([x[k] for x in combined]) for k in combined[0]})
 pd.DataFrame(records).to_csv(out/f'{enc}_seeds.csv',index=False)
 pd.DataFrame(foldscores).to_csv(out/f'{enc}_folds.csv',index=False)
if __name__=='__main__':process(sys.argv[1])
