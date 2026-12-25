from metrics import *
from scipy.stats import rankdata
enc=sys.argv[1]
a=dict(np.load(out/f'{enc}_oof.npz'))
t,e,b,w,fold,ids=[a[k] for k in ['t','e','b','w','fold','ids']]
n=len(t);B=cfg['B']
assert n==3654 and sum(e)==92 and b.sum()==2549 and np.allclose(a['individual'].mean(1),a['z'])
rng=np.random.default_rng(cfg['bootstrap'])
# Each row represents paired nonparametric sampling of n participants from all folds.
W=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=B)])
def pairmat(z):
 out=[]
 for label in metrics[:4]:
  if label=='C':
   l=np.flatnonzero(e);r=np.arange(n)
   mask=(t[l,None]<t[None,:])|((t[l,None]==t[None,:])&~e[None,:])
  elif label=='binary_AUROC':
   l=np.flatnonzero(e&b);r=np.flatnonzero(~e&b);mask=1.
  else:
   h=H[0] if label=='AUC5' else H[1]
   l=np.flatnonzero(e&(t<=h));r=np.flatnonzero(t>h);mask=1.
  v=z[l,None]-z[r][None,:]
  eps=0 if label=='binary_AUROC' else 1e-8
  concord=((v>eps)+.5*(abs(v)<=eps))*mask
  L=W[:,l].copy()
  if label.startswith('AUC'):L*=w[l]
  R=W[:,r].copy()
  num=((L@concord)*R).sum(1)
  den=((L@mask)*R).sum(1) if label=='C' else L.sum(1)*R.sum(1)
  assert den.min()>0
  out.append(num/den)
 # Trapezoidal area of weighted PR curve at distinct score thresholds.
 ix=np.flatnonzero(b);ix=ix[np.argsort(-z[ix])]
 ends=np.flatnonzero(np.r_[np.diff(z[ix])!=0,True])
 prs=[]
 for sub in np.array_split(W,40):
  u=sub[:,ix];tp=np.cumsum(u*e[ix],axis=1)[:,ends];tot=np.cumsum(u,axis=1)[:,ends]
  precision=np.divide(tp,tot,out=np.ones_like(tp),where=tot>0)
  dp=np.diff(tp,prepend=0,axis=1)
  prs.extend(((precision+np.column_stack([np.ones(len(u)),precision[:,:-1]]))*.5*dp).sum(1)/tp[:,-1])
 out.append(np.asarray(prs))
 return 100*np.array(out)
vals=[];summ=[];sens=[];seedmetrics=[]
for i,m in enumerate(models):
 z=a['z'][:,i]
 v=pairmat(z);vals.append(v)
 check=evaluate(t,e,b,z,w)
 np.testing.assert_allclose(v[:,0],[check[k] for k in metrics],atol=1e-7)
 for j in [1,97,4200]:
  rr=np.repeat(np.arange(n),W[j].astype(int))
  c=evaluate(t[rr],e[rr],b[rr],z[rr],w[rr])
  np.testing.assert_allclose(v[:,j],[c[k] for k in metrics],atol=1e-7)
 for k,x in zip(metrics,v):
  summ.append([enc,m,k,x[0],*np.percentile(x[1:],[2.5,97.5])])
 for j,s in enumerate(seeds):
  seedmetrics.append(dict(encoder=enc,model=m,seed=s,**evaluate(t,e,b,a['individual'][:,j,i],w)))
 ranked=z.copy()
 for f in range(4):ranked[fold==f]=rankdata(z[fold==f])/(fold==f).sum()
 for label,zz in [('raw',z),('training_z',a['std'][:,i]),('within_fold_rank',ranked)]:
  sens.append(dict(encoder=enc,model=m,method=label,**evaluate(t,e,b,zz,w)))
 print(enc,m,np.round(v[:3,0],3),flush=True)
np.savez_compressed(out/f'{enc}_bootstrap.npz',stats=np.array(vals),metrics=metrics,models=models)
pd.DataFrame(summ,columns=['encoder','model','metric','estimate','low','high']).to_csv(out/f'{enc}_summary.csv',index=False)
pd.DataFrame(sens).to_csv(out/f'{enc}_sensitivity.csv',index=False)
pd.DataFrame(seedmetrics).to_csv(out/f'{enc}_pooled_seeds.csv',index=False)
