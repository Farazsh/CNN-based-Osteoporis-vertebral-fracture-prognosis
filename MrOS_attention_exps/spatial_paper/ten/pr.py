from metrics import *
import openpyxl
from openpyxl.styles import Font,PatternFill
A={k:dict(np.load(out/f'{k}_oof.npz')) for k in encs}
a=A['Frozen']
for k in ['ids','fold','e','t','w']:np.testing.assert_array_equal(a[k],A['Cox'][k])
t,e,f=a['t'],a['e'],a['fold']
n=len(t)
W=np.vstack([np.ones(n),np.random.default_rng(cfg['bootstrap']).multinomial(n,np.full(n,1/n),size=cfg['B'])])
def score(z,b):
 p,r,_=precision_recall_curve(y,z,sample_weight=b)
 return 100*auc(r,p)
def bootstrap(z):
 ix=np.flatnonzero(q);ix=ix[np.argsort(-z[ix])]
 ends=np.flatnonzero(np.r_[np.diff(z[ix])!=0,True])
 vals=[]
 for chunk in np.array_split(W,50):
  w=chunk[:,ix]*q[ix]
  tp=np.cumsum(w*y[ix],axis=1)[:,ends]
  den=np.cumsum(w,axis=1)[:,ends]
  p=np.divide(tp,den,out=np.ones_like(tp),where=den>0)
  vals.extend(50*((p+np.column_stack([np.ones(len(w)),p[:,:-1]]))*np.diff(tp,prepend=0,axis=1)).sum(1)/tp[:,-1])
 for j in [0,1,97,4200]:
  np.testing.assert_allclose(vals[j],score(z,W[j]*q),atol=1e-8)
 return np.array(vals)
def ci(x):return [x[0],*np.percentile(x[1:],[2.5,97.5])]
B={};M={};summary=[];runs=[];tests=[]
for year,h in zip([5,10],H):
 y=e&(t<=h);q=a['w']*y
 for i in range(4):
  tr=f!=i
  km=CensoringDistributionEstimator().fit(Surv.from_arrays(e[tr],t[tr]))
  q[(f==i)&(t>h)]=1/km.predict_proba(np.array([h]))[0]
  np.testing.assert_allclose(km.predict_ipcw(Surv.from_arrays(e[~tr],t[~tr])),a['w'][~tr])
 assert (q>0).sum()==y.sum()+(t>h).sum()
 for enc in encs:
  for j,m in enumerate(models):
   key=(year,enc,m);z=A[enc]['z'][:,j]
   B[key]=bootstrap(z)
   folds=[];v=[]
   for i in range(4):
    b=q*(f==i)
    folds.append(score(z,b))
    v.append([score(s,b) for s in A[enc]['individual'][:,:,j].T])
    runs.extend([[year,enc,m,i,s,x] for s,x in zip(seeds,v[-1])])
   M[key]=np.mean(v,axis=0)
   summary.append([*key,*ci(B[key]),*folds,np.mean(folds),np.std(folds,ddof=1),M[key].mean(),M[key].std(ddof=1),100*q[y].sum()/q.sum(),y.sum(),sum(t>h),sum(q==0)])
   print(key,np.round(ci(B[key]),3),flush=True)
 for typ,enc,m,ref,r in [('C6',k,'C6',k,l) for k in encs for l in models[:-1]]+[('encoder','Cox',l,'Frozen',l) for l in models]:
  x=(year,enc,m);b=(year,ref,r);v=M[x]-M[b];res=ttest_rel(M[x],M[b],alternative='greater')
  tests.append([typ,*x,ref,r,*ci(B[x]-B[b]),v.mean(),v.std(ddof=1),sum(v>0),res.statistic,9,res.pvalue])
T=pd.DataFrame(tests,columns='family year encoder model ref_encoder ref delta low high paired_mean paired_sd wins t df p_raw'.split())
for _,g in T.groupby('family'):
 ix=g.p_raw.sort_values().index
 T.loc[ix,'p_Holm']=np.minimum(1,np.maximum.accumulate(T.loc[ix,'p_raw'].to_numpy()*np.arange(len(g),0,-1)))
T['significant']=T.p_Holm<.05
S=pd.DataFrame(summary,columns='year encoder model estimate low high fold0 fold1 fold2 fold3 fold_mean fold_SD seed_mean seed_SD prevalence cases controls censored'.split())
R=pd.DataFrame(runs,columns='year encoder model fold seed AUPRC'.split())
assert len(R)==960 and len(T)==32 and len(S)==24
np.savez_compressed(out/'PR_bootstrap.npz',**{'_'.join(map(str,k)):v for k,v in B.items()})
book=out/'Ten_seed_results.xlsx'
with pd.ExcelWriter(book,mode='a',if_sheet_exists='replace',engine='openpyxl') as writer:
 for label,data in [('PR horizons',S),('PR tests',T),('PR runs',R)]:
  data.to_csv(out/(label.replace(' ','_')+'.csv'),index=False)
  data.to_excel(writer,sheet_name=label,index=False)
  ws=writer.sheets[label];ws.freeze_panes='D2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:
   h=col[0];h.font=Font(color='FFFFFF',bold=True);h.fill=PatternFill('solid',fgColor='18556D')
   ws.column_dimensions[h.column_letter].width=16
   for cell in col[1:]:
    if isinstance(cell.value,float):cell.number_format='0.0000E+00' if h.value.startswith('p_') else '0.000'
 ws=writer.sheets['Overview']
 for note in ['PR horizons and PR runs give IPCW trapezoidal AUPRC (%) on MrOS-Full at 5 and 10 years. Original AUPRC is binary on MrOS-CNN.', 'PR tests use separate Holm families across both horizons (20 C6 comparisons and 12 encoder comparisons). Same seeds and bootstrap draws.', 'Cases weighted by inverse training censoring survival at fracture, controls at horizon. Earlier censoring excluded. Prevalence is weighted.']:
  if note not in [c.value for c in ws['A']]:ws.append([note])
 ws.auto_filter.ref=ws.dimensions
