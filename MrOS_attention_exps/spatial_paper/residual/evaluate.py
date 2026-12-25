import os
from pathlib import Path
import numpy as np,pandas as pd,sys,json
from sksurv.metrics import integrated_brier_score,concordance_index_ipcw
from sksurv.util import Surv
from scipy.stats import rankdata
from itertools import combinations
out=Path('residual/results');out.mkdir(exist_ok=True)
root=Path('residual')
raw=Path(json.loads(Path('../../survival_outputs/extracted_features/extraction_config.json').read_text())['labels'])
info=pd.read_csv(raw.with_name(raw.stem+'_baseline_extended.csv'),sep=';',low_memory=False).drop_duplicates('SubjectID').set_index('SubjectID')
death=pd.read_sas(os.environ['MROS_EFAUG21'],encoding='latin1').set_index('ID')
seeds=[42,123,2026]
def observed(t,e,dead,h):
 s=net=1.;cif=0.
 for u in np.unique(t[(e|dead)&(t<=h)]):
  n=(t>=u).sum();a=(t[e]==u).sum();b=(t[dead]==u).sum()
  cif+=s*a/n;s*=1-(a+b)/n;net*=1-a/n
 return 100*(1-net),100*cif
def pairs(t,e,c):
 return [np.where(v) for v in [(e&c)[:,None]&(~e&c)[None,:],e[:,None]&((t[:,None]<t)|((t[:,None]==t)&~e))]]
def concord(z,lr,eps=0):
 l,r=lr;x=z[l].astype(float)-z[r];return (x>eps)+.5*(abs(x)<=eps)
def metrics(z,P):return np.array([concord(z,p,t).mean()*100 for p,t in zip(P,[0,1e-8])])
def pct(z):return rankdata(z)*100/len(z)
def js(a,b):
 m=(a+b)/2
 return sum((x*np.log((x+1e-12)/(m+1e-12))).sum(-1)*.5 for x in [a,b])
def evaluation(enc):
 src=root/enc
 rows=[];cal=[];groups=[];screen=[];stability=[];vectors={};profiles=[];seen=set()
 names={p.name:p for p in sorted(src.glob('P*/*')) if p.is_dir()}
 paths=list(names.values())
 for f in range(4):
  first=paths[0]/f'outer{f}/outer'
  base=dict(np.load(first/'42/scores.npz'))
  t,e,b,ids,tt,ee,trids=[base[k] for k in ['t','e','cnn','ids','times','events','train_ids']]
  assert set(ids).isdisjoint(trids) and not seen.intersection(ids);seen.update(ids)
  assert len(ids)+len(tt)==3654
  P=pairs(t,e,b);T=pairs(tt,ee,pd.read_csv('../../survival_outputs/figures_en/oof.csv',index_col=0).loc[trids].cnn.values)
  tr=Surv.from_arrays(ee,tt);va=Surv.from_arrays(e,t)
  u=tt[ee];days=np.linspace(365.25,3652.5,31)
  dead=(death.loc[ids].EFSTATUS.values==1)&(death.loc[ids].FUCDTIME.values==t)&~e
  a=info.loc[ids];pair=base['valid'].all(1)
  ref={s:dict(np.load(src/'reference'/f'{f}_{s}.npz')) for s in seeds}
  ranks={};vectors[f]=[]
  for name in ['Image','Anchored']+list(names):
   maps=[];zs=[];rs=[]
   for s in seeds:
    path=(names[name] if name in names else paths[0])/f'outer{f}/outer'/str(s)
    r=dict(np.load(path/'scores.npz'))
    assert np.array_equal(ids,r['ids']) and np.array_equal(trids,r['train_ids']) and np.array_equal(ids,ref[s]['ids'])
    z,fit=r['z'],r['fit']
    extra={}
    if name=='Image':z,fit=r['base'],r['basefit'];maps.append(ref[s]['refmap'])
    elif name=='Anchored':z,fit=ref[s]['z'],ref[s]['fit']
    elif 'maps' in r:
     maps.append(r['maps']);extra['JS_reference']=js(r['maps'],ref[s]['refmap']).mean()
    auc,c=metrics(z,P);ta,tc=metrics(fit,T)
    if name in names:
     log=json.loads((path/'done.json').read_text())[0]
     np.testing.assert_allclose([auc,c,ta,tc],100*np.array([log[k] for k in ['auc','C','train_auc','train_c']]),atol=1e-6)
     if (path/'shuffle.npz').exists():
      with np.load(path/'shuffle.npz') as sh:
       for key,scores in [('profile',sh['pred'][1:]),('query',sh['query'])]:
        if len(scores):
         diff=[auc,c]-np.mean([metrics(q,P) for q in scores],0)
         extra[key+'_auc_cost'],extra[key+'_C_cost']=diff
    hz=np.array([1/np.exp(fit[tt>=i].astype(float)).sum() for i in u])
    risk=lambda h:-np.expm1(-np.exp(z.astype(float))[:,None]*((np.atleast_1d(h)[:,None]>=u)*hz).sum(1))
    ibs=integrated_brier_score(tr,va,1-risk(days),days)
    uno=concordance_index_ipcw(tr,va,z,tau=3653)[0]
    rows.append(dict(encoder=enc,model=name,fold=f,seed=s,train_auc=ta,auc=auc,gap=ta-auc,train_c=tc,C=c,Cgap=tc-c,Uno=100*uno,IBS=ibs,**extra))
    zs.append(z);rs.append(risk([1826.25,3652.5]))
   ranks[name]=pct(np.mean([pct(z) for z in zs],0))
   if maps:
    stability.append([enc,name,f,np.mean([(m.argmax(1)==n.argmax(1)).mean()*100 for m,n in combinations(maps,2)]),np.mean([js(m,n).mean() for m,n in combinations(maps,2)])])
   for top in [5,10,20,30]:
    caught=(ranks[name]>100-top)&e;orig=(ranks['Image']>100-top)&e
    screen.append([enc,name,f,top,e.sum(),caught.sum(),(caught&~orig).sum(),(~caught&orig).sum()])
   for ix,h in enumerate([1826.25,3652.5]):
    pred=np.mean(rs,0)[:,ix];binid=pd.qcut(pred,5,labels=False,duplicates='drop')
    for num in range(6):
     pick=binid==num-1 if num else np.ones(len(e),bool)
     if pick.any():cal.append([enc,name,f,5*(ix+1),num,pick.sum(),pred[pick].mean()*100,*observed(t[pick],e[pick],dead[pick],h)])
   for lab,sel in {'Age <75':a.GIAGE1<75,'Age 75+':a.GIAGE1>=75,'BMI <25':a.HWBMI<25,'BMI 25+':a.HWBMI>=25,'SQ0':a.XMMAXSQ==0,'SQ1+':a.XMMAXSQ>0,'1 vertebra':~pair,'2 vertebrae':pair,'QCT lower':a.QSVTTBMD<info.loc[trids].QSVTTBMD.median(),'QCT upper':a.QSVTTBMD>=info.loc[trids].QSVTTBMD.median()}.items():
    sel=np.asarray(sel);l,r0=P[0];mask=sel[l]&sel[r0]
    groups.append([enc,name,f,lab,sel.sum(),e[sel].sum(),mask.sum(),np.mean([concord(z,P[0])[mask].sum() for z in zs])])
   vectors[f].append([np.mean([concord(z,p,eps) for z in zs],0) for p,eps in zip(P,[0,1e-8])])
  np.savez_compressed(out/f'{enc}_pairs{f}.npz',models=['Image','Anchored']+list(names),auc=np.array([v[0] for v in vectors[f]]),C=np.array([v[1] for v in vectors[f]]),t=t,e=e,b=b)
  print(enc,f,len(names),flush=True)
 assert len(seen)==3654
 for key,x in [('metrics',pd.DataFrame(rows)),('screen',pd.DataFrame(screen,columns='encoder model fold top events hits recovered lost'.split())),('groups',pd.DataFrame(groups,columns='encoder model fold group N events pairs concordant'.split())),('maps',pd.DataFrame(stability,columns='encoder model fold agreement JS'.split())),('calibration',pd.DataFrame(cal,columns='encoder model fold year quintile N predicted KM AJ'.split()))]:
  x.to_csv(out/f'{enc}_{key}.csv',index=False)
if __name__=='__main__':evaluation(sys.argv[1])
