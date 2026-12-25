import numpy as np,pandas as pd
from pathlib import Path
rng=np.random.default_rng(20261222)
out=[]
for f in range(4):
 root=Path('ensemble')/f'outer{f}'
 data={(m,s):dict(np.load(root/f'{m}_{s}/refit/ensemble.npz')) for m in ['Image','Free'] for s in [42,123,2026]}
 d=data['Image',42]
 for r in data.values():assert np.array_equal(d['ids'],r['ids'])
 e,t,c=d['e'],d['t'],d['cnn']
 n=len(t)
 w=rng.multinomial(n,np.full(n,1/n),size=2000).astype(float)
 w=np.vstack([np.ones(n),w])
 for label,mask,tol in [('AUC',(e&c)[:,None]&(~e&c)[None,:],0),('C',e[:,None]&((t[:,None]<t)|((t[:,None]==t)&~e)),1e-8)]:
  l,r=np.where(mask)
  def score(m,k):
   delta=np.stack([data[m,s][k][l].astype(float)-data[m,s][k][r] for s in [42,123,2026]])
   return ((delta>tol)+.5*(abs(delta)<=tol)).mean(0)
  vectors={'den':np.ones(len(l))}
  for k in ['Single','Wide','InnerChoice','SWA','EMA80','EMA90']:
   for m in ['Free','Image']:vectors[m+k]=score(m,k)
  scores=np.vstack(list(vectors.values()))
  y=np.vstack([(v[:,l]*v[:,r])@scores.T for v in np.array_split(w,40)])
  table=pd.DataFrame(y/y[:,0:1]*100,columns=vectors.keys())
  for k in ['Single','Wide','InnerChoice','SWA','EMA80','EMA90']:
   for m,j in [('Free','Image'),('Free','Single'),('Image','Single')]:
    if j=='Single' and k=='Single':continue
    diff=table[m+k]-table['Image'+k if j=='Image' else m+j]
    out.append([label,k,m+' vs '+j,f,diff.to_numpy()])
rows=[]
for keys,g in pd.DataFrame(out,columns=['Metric','Method','Contrast','Fold','Diff']).groupby(['Metric','Method','Contrast']):
 x=np.mean(g.Diff.tolist(),axis=0)
 rows.append([*keys,x[0],*np.percentile(x[1:],[2.5,97.5])])
pd.DataFrame(rows,columns=['Metric','Method','Contrast','Delta pp','Lower','Upper']).to_csv('ensemble/intervals.csv',index=False)
