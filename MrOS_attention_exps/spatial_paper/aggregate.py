from pathlib import Path
import numpy as np,pandas as pd,json,itertools
from scipy.special import rel_entr
m=[];dist=[];effects=[];imp=[];diag=[]
def js(a,b):
 return (rel_entr(a,(a+b)/2)+rel_entr(b,(a+b)/2)).sum(-1)*.5
for f in range(4):
 maps={}
 for enc in ['Frozen','Cox','Frozen Inner']:
  where='inner_' if enc=='Frozen Inner' else ''
  keyenc=enc.split()[0]
  for seed in [42,123,2026]:
   p=np.load(f'{where}maps/{keyenc}/{f}_{seed}.npz');maps[enc,seed]=p['attention']
   folder=Path(where+'diagnostics')/keyenc
   imp.append(pd.read_csv(folder/f'importance_S{seed}_F{f}.csv').assign(encoder=enc))
   diag.append(dict(encoder=enc,**json.loads((folder/f'C00_S{seed}_F{f}.json').read_text())))
   x=np.load(folder/f'C00_S{seed}_F{f}.npz')
   z=np.load(f'pilot/{keyenc}/Free_{seed}/fold{f}/validation.npz')
   for k,v in dict(age_change_js=js(p['map70'],p['map80']),age_logrisk_change=p['score80']-p['score70'],interaction=x['full']-x['additive'],abs_interaction=abs(x['full']-x['additive'])).items():
    for g,i in [('All',np.ones(len(v),bool)),('Event',z['e']),('No observed event',~z['e'])]:
     effects.append([enc,seed,f,g,k,v[i].mean(),*np.percentile(v[i],[10,50,90])])
  m.append(pd.read_csv(f'{where}maps/{keyenc}/{f}.csv').assign(encoder=enc))
 for a,b in itertools.combinations(maps,2):
  if a[0]!=b[0] and a[1]!=b[1]:continue
  x,y=maps[a],maps[b]
  dist.append([f,*a,*b,js(x,y).mean(),(x.argmax(1)==y.argmax(1)).mean()])
pd.DataFrame(dist,columns='fold encoder1 seed1 encoder2 seed2 js_nats top_agreement'.split()).to_csv('stability.csv',index=False)
pd.DataFrame(effects,columns='encoder seed fold group test mean p10 median p90'.split()).to_csv('effects.csv',index=False)
pd.DataFrame(diag).to_csv('diagnostics.csv',index=False)
pd.concat(imp).groupby(['encoder','variable','fold'])[['AUROC_drop_pp','C_drop_pp']].mean().reset_index().to_csv('importance.csv',index=False)
pd.concat(m).groupby(['encoder','test','fold'])[['auc','c','mean_abs_score_change','js_nats']].mean().reset_index().to_csv('spatial.csv',index=False)
