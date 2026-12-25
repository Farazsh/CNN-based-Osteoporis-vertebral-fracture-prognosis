from audit import *
seeds=[42,123,2026]
rows=[];boot=[]
for fold in range(4):
 models={}
 path=f'pilot/Frozen/Free_42/fold{fold}/validation.npz'
 d=np.load(path);e=d['e'];b=d['cnn'];t=d['t'];ids=d['ids']
 for f in sorted(Path('.').glob(f'*/*/*_*/fold{fold}/validation.npz')):
  enc=f.parts[1];model=f.parts[2].split('_')[0]
  if f.parts[0]=='fixed':model='Fixed '+model
  z=np.load(f)
  assert np.array_equal(z['ids'],ids)
  models.setdefault(enc+' '+model,[]).append(z['z'].astype(float))
 for f in sorted(Path(f'internal/outer{fold}').glob('*/refit/validation.npz')):
  z=np.load(f);assert np.array_equal(z['ids'],ids)
  models.setdefault('Frozen Inner '+f.parts[2].split('_')[0],[]).append(z['z'].astype(float))
 for enc in ['Frozen','Cox','Frozen Inner']:
  where='inner_' if enc=='Frozen Inner' else ''
  keyenc=enc.split()[0]
  for seed in seeds:
   z=np.load(f'{where}diagnostics/{keyenc}/C00_S{seed}_F{fold}.npz')
   models.setdefault(enc+' Additive',[]).append(z['additive'])
  f=Path(f'{where}maps/{keyenc}/extra{fold}.npz')
  if f.exists():
   with np.load(f) as ex:
    for name in ['Top','Other','Image','Bottom','Replay']:models[enc+' CT '+name]=ex[name].astype(float)
    for name in ['Rand','Swap']:
     models[enc+' CT '+name]=np.concatenate([ex[k] for k in ex if k.startswith(name)]).astype(float)
 for seed in seeds:
  z=np.load(f'../sensitivity/ClinicalFast_seed{seed}/fold{fold}/validation.npz')
  assert np.array_equal(z['ids'],ids)
  models.setdefault('Clinical Cox',[]).append(z['z'].astype(float))
 q=pd.read_csv('../../survival_outputs/rsf_ablation/predictions.csv')
 q=q[q.model=='clinical+qct'].set_index('SubjectID').loc[ids]
 assert (q.fold==fold).all()
 models['Clinical QCT RSF']=[q.risk.to_numpy()]*3
 models['Full10 CNN']=[pd.read_csv(f'../../survival_outputs/cox_encoder/full10/fold{fold}.csv').set_index('SubjectID').loc[ids].log_hazard.to_numpy()]*3
 cfg=json.loads(Path(f"../../survival_outputs/rsf_finetuned_3468059/fold{fold}/extraction_config.json").read_text())
 src,=Path(cfg["checkpoint"]).parent.glob("*sigmoid_results_fold_*.csv")
 old=pd.read_csv(src,sep=";");assert old.Dataset.eq(fold).all()
 models["Baseline CNN 3468059"]=[old.groupby("SubjectID").Sigmoid_split4.mean().loc[ids].to_numpy()]*3
 assert e[b].sum()==e.sum()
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
   x=sum_pairs(mask*mat/len(logrisk))/denom[ix]
   check=np.mean([roc_auc_score(e[b],z[b]) if ix==0 else concordance_index_censored(e,t,z)[0] for z in logrisk])
   assert abs(x[0]-check)<1e-8
   vals.append(x)
  assert len(logrisk) in [3,15,18]
  rows.append(dict(model=k,fold=fold,auc=vals[0][0],harrell_c=vals[1][0]))
  scores.append(np.stack(vals,-1))
 boot.append(dict(zip(models,scores)))
res=[]
for enc in ['Frozen','Cox','Frozen Inner']:
 for name in ['Free','Heads','Standard','Fixed Free','Fixed FastFree','CT Replay','CT Rand','CT Swap','CT Image','CT Other']:
  key=enc+' '+name
  for k in models:
   if name.startswith('CT') and k!=enc+' CT Top':continue
   if key not in models or key==k:continue
   r=np.array([v[key]-v[k] for v in boot])*100
   for j,metric in enumerate(['AUROC','Harrell C']):
    m=r[:,:,j].mean(0);lo,hi=np.percentile(m[1:],[2.5,97.5])
    res.append([key,k,metric,m[0],lo,hi,(r[:,0,j]>0).sum()])
pd.DataFrame(res,columns=['reference','comparator','metric','gain_pp','lower','upper','positive_folds']).to_csv('paired.csv',index=False)
a=pd.DataFrame(rows)
a.to_csv('folds.csv',index=False)
a.groupby('model')[['auc','harrell_c']].agg(['mean','std']).to_csv('benchmark.csv')
