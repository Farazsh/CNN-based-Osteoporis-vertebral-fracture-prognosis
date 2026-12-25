import pandas as pd,numpy as np,json
from pathlib import Path
from scipy.stats import mannwhitneyu,fisher_exact
root=Path('fresh/errors')
fields='GIAGE1 HWBMI XMMAXSQ FFHIP_EVER FFWST_EVER MHDIAB CARDIAC_ANY MUMEDOST TUDRPRWK TURSMOKE'.split()
src=Path(json.loads(Path('../../survival_outputs/extracted_features/extraction_config.json').read_text())['labels'])
raw=pd.read_csv(src.with_name(src.stem+'_baseline_extended.csv'),sep=';',low_memory=False)
raw=raw[raw.TimeToFrax>0]
df=raw.drop_duplicates('SubjectID').set_index('SubjectID').copy()
df['patches']=raw.groupby('SubjectID').size()
df['missing']=df[fields].isna().any(axis=1).astype(int)
df['years']=df.TimeToFrax/365.25
df['SQ0']=(df.XMMAXSQ==0).where(df.XMMAXSQ.notna()).astype(float)
seeds=[42,123,2026]
def rank(x):return pd.Series(x).rank(pct=True).to_numpy()*100
parts=[]
for f in range(4):
 sets=[]
 for s in seeds:
  a=dict(np.load(root/f'f{f}_{s}.npz'))
  b=np.load(next(Path(f'fresh/outer{f}/Image').glob(f'*/{s}/refit/scores.npz')))
  assert np.array_equal(a.pop('ids'),b['ids'])
  g=df.loc[b['ids']].copy()
  assert (g.Dataset==f).all() and (g.IF10SQ1==b['e']).all()
  g['cnn']=b['cnn']
  a['image']=b['z']
  sets.append({k:rank(v) for k,v in a.items()})
 for k in a:
  g['P_'+k]=rank(np.mean([x[k] for x in sets],0))
 for k in ['full','image']:
  g['missSeeds_'+k]=np.sum([x[k]<=80 for x in sets],0)
 parts.append(g)
d=pd.concat(parts)
assert len(d)==3654 and d.index.is_unique and d.IF10SQ1.sum()==92
e=d[d.IF10SQ1==1].copy()
assert e.cnn.all()
def group(t):
 return np.select([(e.P_full<=t)&(e.P_image<=t),e.P_full<=t,e.P_image<=t],['Both missed','Anchored missed','Image missed'],default='Both caught')
e['status']=group(80)
e['loss']=e.P_image-e.P_full
for f in range(4):
 for k in ['image','full','base','add','attention']+fields:
  vals=[]
  for s in seeds:
   a=np.load(next(Path(f'fresh/outer{f}/Image').glob(f'*/{s}/refit/scores.npz')))
   b=np.load(root/f'f{f}_{s}.npz')
   z=a['z'] if k=='image' else b[k]
   l=a['e'];r=a['cnn']&~l
   diff=z[l,None]-z[r]
   vals.append(((diff>0)+.5*(diff==0)).mean(1)*100)
  e.loc[a['ids'][l],'A_'+k]=np.mean(vals,0)
e['auc_loss']=e.A_image-e.A_full
e['case']=['F%d-%02d'%(f,i) for f,i in zip(e.Dataset,e.groupby('Dataset').cumcount()+1)]
e[['case']].to_csv(root/'private_link.csv')
e=e.reset_index(drop=True)
miss=e.P_full<=80
metrics=fields+['years','SQ0','patches','missing','QSVTTBMD','QSVMIBMD']
rows=[]
for k in metrics:
 a,b=[e.loc[u,k].dropna() for u in [miss,~miss]]
 if e[k].nunique()==2:
  p=fisher_exact(pd.crosstab(miss,e[k]))[1];test='Fisher'
 elif k=='TURSMOKE':
  from scipy.stats import chi2_contingency
  p=chi2_contingency(pd.crosstab(miss,e[k]))[1];test='Chi-square'
 else:p=mannwhitneyu(a,b)[1];test='Mann-Whitney'
 rows.append([k,len(a),len(b),a.mean(),b.mean(),a.median(),b.median(),test,p])
profile=pd.DataFrame(rows,columns=['Variable','N missed','N caught','Mean missed','Mean caught','Median missed','Median caught','Test','p'])
ix=profile.p.sort_values().index
profile.loc[ix,'BH q']=np.minimum.accumulate((profile.p.loc[ix].values*len(ix)/np.arange(1,len(ix)+1))[::-1])[::-1].clip(max=1)
print(profile.sort_values('p').head(7).round(5).to_string(index=False))
sens=[]
for t in [95,90,85,80,75,70]:
 for f in ['All',0,1,2,3]:
  z=e if f=='All' else e[e.Dataset==f]
  a=z.P_full>t;b=z.P_image>t
  sens.append([100-t,f,len(z),sum(a),sum(b),sum(~a&~b),sum(~a&b),sum(a&~b),100*a.mean(),100*b.mean()])
sens=pd.DataFrame(sens,columns=['Top %','Fold','Events','Anchored hits','Image hits','Both missed','Anchored only FN','Image only FN','Anchored sensitivity','Image sensitivity'])
aucs=e.groupby('Dataset')[['A_image','A_base','A_add','A_attention','A_full']].mean()
aucs.loc['Mean']=aucs.mean()
order=['case','Dataset','status','loss','auc_loss','P_image','P_base','P_add','P_attention','P_full','missSeeds_full','missSeeds_image','years','Site','patches','missing']+fields+['QSVTTBMD','QSVMIBMD']
cases=e[order].sort_values('auc_loss',ascending=False)
neutral=e[['case','status','Dataset','A_image','A_full']].copy()
for k in fields:neutral[k]=e.A_full-e['A_'+k]
note="""Fresh nested HPO, frozen BYOL, wide prediction averaging. Retrospective error audit on development folds only.
All 92 observed events belong to the binary cohort. No censored participant was labeled a non-event for the screening analysis.
P = risk percentile within outer fold of MrOS-Full. Average seed percentiles then rerank. Higher means higher predicted risk.
Primary operational cutoff is P > 80. It is an exploratory capacity assumption, not a calibrated clinical threshold.
Anchored missed = caught by image only. Image missed = caught by anchored only. missSeeds counts individual seeds below or at cutoff.
loss = P_image minus P_full. auc_loss = difference in event-specific concordance against binary controls averaged over seeds (pp).
A scores reproduce original MrOS-CNN AUROCs in percent. Within each fold mean event contribution equals AUROC.
base = anchored weights with all clinical inputs and missing flags zero. add = base plus direct clinical score.
attention = full minus direct score. full = anchored model. image = independently fitted image-only model. No refitting in replays.
Neutralization = original event concordance minus concordance after setting one variable to reference for all patients. Negative means improved after removal.
Reference is standardized zero, smoking category 0, missing flag 0. Perturbations include control shifts and are not causal.
Profile compares 33 missed with 59 caught among fractures. BH correction across 16 exploratory comparisons. No covariate adjustment.
SQ0 = XMMAXSQ equal to 0 where observed. Missing = any missing model variable. QCT measures in source units. Smoking is categorical.
Small subgroups, post hoc cutoff and repeat use of the development cohort limit generalization. Case codes link locally via private_link.csv.""".splitlines()
sheets={'Thresholds':sens,'Profile':profile,'Replay AUROC':aucs.reset_index(),'Missed':cases[cases.status.isin(['Both missed','Anchored missed'])],'All events':cases,'Neutralization':neutral,'Site':pd.crosstab(e.Site,e.status).reset_index(),'Guide':pd.DataFrame({'Definitions':note})}
from openpyxl.styles import Font,PatternFill
with pd.ExcelWriter(root/'Failure_audit.xlsx',engine='openpyxl') as w:
 for name,x in sheets.items():
  x.to_excel(w,sheet_name=name,index=False)
  ws=w.sheets[name];ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:
   h=col[0];h.font=Font(color='FFFFFF',bold=True);h.fill=PatternFill('solid',fgColor='18556D')
   ws.column_dimensions[h.column_letter].width=175 if name=='Guide' else max(15,len(h.value)+4,22 if h.value=='status' else 0)
   for cell in col[1:]:
    if isinstance(cell.value,float):cell.number_format='0.00E+00' if h.value in ['p','BH q'] else '0.00000' if name=='Profile' else '0.000'
import openpyxl
wb=openpyxl.load_workbook(root/'Failure_audit.xlsx',read_only=True)
assert wb['Missed'].max_row==34 and wb['All events'].max_row==93
print(sheets['Site'])
