import os
from audit import *
from sksurv.metrics import integrated_brier_score
from sksurv.nonparametric import kaplan_meier_estimator
D=pd.read_sas(os.environ['MROS_EFAUG21'],encoding='latin1').set_index('ID')
def observed(t,e,death,h):
 s=net=1.;cif=0.
 for u in np.unique(t[(e|death)&(t<=h)]):
  n=(t>=u).sum();d=(t[e]==u).sum();comp=(t[death]==u).sum()
  cif+=s*d/n;s*=1-(d+comp)/n;net*=1-d/n
 return 1-net,cif
out=[];sub=[];cal=[];km=[];allz=[]
for p in sorted(Path('.').glob('*/*/*_*/checkpoints.csv'))+sorted(Path('internal/outer0').glob('*_*/refit/validation.npz')):
 enc=p.parts[1];model,seed=p.parts[2].split('_')
 inside=p.parts[0]=='internal'
 if inside:enc='Frozen Inner'
 for f in range(4):
  d=np.load(Path('internal')/f'outer{f}'/p.parts[2]/'refit/validation.npz' if inside else p.parent/f'fold{f}/validation.npz')
  orig=np.load(f'pilot/Frozen/Free_{seed}/fold{f}/validation.npz') if inside else d
  z,t,e,b,tt,ee,fit=[d[k] for k in ['z','t','e','cnn','times','events','fit']]
  tr=Surv.from_arrays(ee,tt);va=Surv.from_arrays(e,t)
  days=np.linspace(365.25,3652.5,31)
  rate=np.exp(fit.astype(float))
  u=tt[ee];base=np.array([1/rate[tt>=j].sum() for j in u])
  prob=-np.expm1(-np.exp(z.astype(float))[:,None]*((days[:,None]>=u)*base).sum(1))
  ibs=integrated_brier_score(tr,va,1-prob,days)
  for yr,h in [(5,1826.25),(10,3652.5)]:
   r=-np.expm1(-np.exp(z.astype(float))*base[u<=h].sum())
   out.append([enc,model,seed,f,yr,cumulative_dynamic_auc(tr,va,z,[h])[0][0],brier_score(tr,va,1-r,[h])[1][0],ibs,r.mean()])
   if model=='Free':
    a=D.loc[d['ids']];dead=(a.EFSTATUS.values==1)&(a.FUCDTIME.values==t)&~e
    allz.append(pd.DataFrame(dict(enc=enc,seed=seed,fold=f,year=yr,id=d['ids'],r=r,t=t,e=e,death=dead)))
  if model in ['Free','Image','Standard','Drop']:
   age,bmi,sq=orig['raw'].T
   for name,i in {'Age <75':age<75,'Age >=75':age>=75,'BMI <25':bmi<25,'BMI >=25':bmi>=25,'SQ >=1':sq>.5,'SQ 0':sq<=.5,'Single':~orig['levels'].all(1),'Pair':orig['levels'].all(1)}.items():
    m=i&b
    sub.append([enc,model,seed,f,name,i.sum(),e[i].sum(),m.sum(),roc_auc_score(e[m],z[m]) if len(set(e[m]))==2 else np.nan,concordance_index_censored(e[i],t[i],z[i])[0] if e[i].any() else np.nan])
pd.DataFrame(out,columns='encoder model seed fold year dynamic_auc brier IBS_1_10 predicted'.split()).to_csv('horizons.csv',index=False)
pd.DataFrame(sub,columns='encoder model seed fold group n events binary_n auc c'.split()).to_csv('subgroups.csv',index=False)
for (enc,yr),a in pd.concat(allz).groupby(['enc','year']):
 a=a.groupby('id').agg(dict(r='mean',t='first',e='first',death='first',fold='first'))
 a['group']=a.groupby('fold').r.transform(lambda s:pd.qcut(s,4,labels=False)+1)
 for group,x in [('All',a),*a.groupby('group')]:
  h=365.25*yr;t=x.t.values;e=x.e.values;death=x.death.values
  cal.append([enc,yr,group,len(x),sum(e&(t<=h)),sum(death&(t<=h)),x.r.mean(),*observed(t,e,death,h)])
  if yr==10:
   for tm,s in zip(*kaplan_meier_estimator(e,t)):km.append([enc,group,tm,s,(t>=tm).sum()])
pd.DataFrame(cal,columns='encoder year quartile n events deaths predicted KM_risk AJ_risk'.split()).to_csv('calibration.csv',index=False)
pd.DataFrame(km,columns='encoder quartile day survival at_risk'.split()).to_csv('KM.csv',index=False)
