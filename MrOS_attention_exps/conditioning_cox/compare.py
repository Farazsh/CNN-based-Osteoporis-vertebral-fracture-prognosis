"""Preserve fold-specific risk sets and the same resampled men for each pair of models."""
import json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from sksurv.metrics import concordance_index_censored
best=json.loads(Path('winners.json').read_text())
seeds=[42,123,2026]
test=[];effects=[];shuffle=[];between=[]
for group in ['Matched','Tuned','Frozen settings']:
 select=best if group=='Tuned' else {k:(12 if group=='Frozen settings' else 0) for k in best}
 estimates=[];draws=[]
 for fold in range(4):
  models={};labels=None
  for key,n in select.items():
   for seed in seeds:
    with np.load(f'{key}/C{n:02}_S{seed}/fold{fold}/validation.npz') as data:
     if labels is None:
      labels=data['ids'];t,e,b=data['t'],data['e'],data['cnn']
     assert np.array_equal(data['ids'],labels) and np.array_equal(e,data['e']) and np.array_equal(b,data['cnn'])
     models.setdefault(key,[]).append(data['z'].astype(float))
  from sksurv.metrics import concordance_index_censored
  # Matched participant order and outcome definitions for historical controls.
  cnn=pd.read_csv(f'../../survival_outputs/cox_encoder/full10/fold{fold}.csv').set_index('SubjectID').loc[labels]
  assert np.array_equal(cnn.event,e) and np.array_equal(cnn.time,t)
  models['Full10']=[cnn.log_hazard.to_numpy()]*3
  for seed in seeds:
   with np.load(f'../sensitivity/ClinicalFast_seed{seed}/fold{fold}/validation.npz') as data:
    assert np.array_equal(data['ids'],labels) and np.array_equal(e,data['e']) and np.array_equal(b,data['cnn'])
    models.setdefault('Clinical',[]).append(data['z'].astype(float))
  sh=[]
  for seed in seeds:
   with np.load(f'diagnostics/C{select["Patient"]:02}_S{seed}_F{fold}.npz') as data:
    np.testing.assert_allclose(data['full'],models['Patient'][seeds.index(seed)],atol=1e-6)
    for k in ['additive','avg_query','no_direct']:models.setdefault(k,[]).append(data[k])
    sh.append(data['shuffle'])
  if group=='Frozen settings':
   for k in list(best)+['additive']:
    for seed in seeds:
     if k=='additive':
      with np.load(f'../conditioning/diagnostics/C00_S{seed}_F{fold}.npz') as data:z=data['additive']
     else:
      with np.load(f'../conditioning/{k}/C00_S{seed}/fold{fold}/validation.npz') as data:
       assert np.array_equal(data['ids'],labels) and np.array_equal(data['e'],e)
       z=data['z'].astype(float)
     models.setdefault('BYOL '+k,[]).append(z)
  # Joint weights, stratified by event, observed binary control and remaining men.
  rng=np.random.default_rng(815+fold);reps=2000
  W=np.ones((reps+1,len(t)))
  for groupmask in [e,(~e)&b,(~e)&(~b)]:
   n=groupmask.sum()
   W[1:,groupmask]=rng.multinomial(n,np.full(n,1/n),size=reps)
  ev=np.flatnonzero(e);tm=t[ev,None]
  masks=[(b&~e)[None,:].repeat(len(ev),0), (tm<t[None,:])|((tm==t[None,:])&~e[None,:])]
  def sum_pairs(matrix):return ((W[:,ev]@matrix)*W).sum(1)
  denom=[sum_pairs(mask.astype(float)) for mask in masks]
  scores=[]
  for k,logrisk in models.items():
   vals=[]
   for ix,(mask,tol) in enumerate(zip(masks,[0.,1e-8])):
    mat=np.zeros_like(mask,dtype=float)
    for z in logrisk:
     diff=z[ev,None]-z
     mat+=(diff>tol)+0.5*(np.abs(diff)<=tol)
    x=sum_pairs(mask*mat/3)/denom[ix]
    check=np.mean([roc_auc_score(e[b],z[b]) if ix==0 else concordance_index_censored(e,t,z)[0] for z in logrisk])
    assert abs(x[0]-check)<1e-8
    vals.append(x)
   scores.append(np.stack(vals,-1))
   test.append(dict(design=group,fold=fold,variant=k,auc=vals[0][0],harrell_c=vals[1][0]))
  estimates.append(np.stack(scores))
  draws.append(scores[0][0]-np.mean(sh,axis=0))
  assert next(iter(models))=='Patient'
 a=np.stack(estimates)
 m=a.mean(0)
 if group=='Frozen settings':
  def scores(key):return m[list(models).index(key)]
  for key in ['Constant10','ImageMIL','MIL_CT','additive','ShuffleTrain','NoResidual','NoPosition','Global']:
   gain=scores('Patient')-scores(key)
   frozen=scores('BYOL Patient')-scores('BYOL '+key)
   for j,metric in enumerate(['AUROC','Harrell C']):
    change=100*(gain[:,j]-frozen[:,j])
    between.append(dict(comparator=key,metric=metric,frozen_gain_pp=frozen[0,j]*100,cox_gain_pp=gain[0,j]*100,change_pp=change[0],change_low=np.quantile(change[1:],.025),change_high=np.quantile(change[1:],.975)))
 for i,k in enumerate(models):
  if k.startswith('BYOL '):continue
  row=dict(design=group,variant=k)
  for j,metric in enumerate(['auc','c']):
   delta=100*(m[0,:,j]-m[i,:,j])
   row.update({metric:100*m[i,0,j],metric+'_sd':100*a[:,i,0,j].std(ddof=1),metric+'_gain_pp':delta[0],metric+'_lo':np.quantile(delta[1:],.025),metric+'_hi':np.quantile(delta[1:],.975),metric+'_fold_wins':int((a[0:,0,0,j]>a[:,i,0,j]).sum())})
  effects.append(row)
 # Direct clinical pathway added to exactly the same MIL architecture.
 for pos,neg in [('ImageMIL','MIL_CT'),('Constant10','ImageMIL')]:
  u,v=list(models).index(pos),list(models).index(neg)
  row=dict(design=group,variant=pos+' vs '+neg)
  for j,metric in enumerate(['auc','c']):
   delta=100*(m[u,:,j]-m[v,:,j])
   row.update({metric+'_gain_pp':delta[0],metric+'_lo':np.quantile(delta[1:],.025),metric+'_hi':np.quantile(delta[1:],.975),metric+'_fold_wins':int((a[:,u,0,j]>a[:,v,0,j]).sum())})
  effects.append(row)
 d=100*np.mean(draws,axis=0)
 for i,row in enumerate(d):shuffle.append(dict(design=group,repeat=i,auc_gain_pp=row[0],c_gain_pp=row[1]))
pd.DataFrame(between).to_csv("encoder_contrasts.csv",index=False)
for name,rows in [('comparisons',effects),('paired_folds',test),('permutations',shuffle)]:
 pd.DataFrame(rows).to_csv(name+'.csv',index=False)
print(pd.DataFrame(effects).round(3).to_string(index=False))
print(pd.DataFrame(shuffle).groupby('design').agg({'auc_gain_pp':['mean','std'],'c_gain_pp':['mean','std']}))
