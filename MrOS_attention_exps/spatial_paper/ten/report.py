from metrics import *
from scipy.stats import t as student
from openpyxl.styles import Font,PatternFill
import openpyxl
def read(k):return pd.concat([pd.read_csv(out/f'{enc}_{k}.csv') for enc in encs],ignore_index=True)
keys=['encoder','model']
raw=read('seeds');ens=read('summary');folds=read('folds');sens=read('sensitivity');pooled=read('pooled_seeds')
assert len(raw)==480 and len(ens)==60 and len(folds)==48 and not raw.duplicated(keys+['fold','seed']).any()
assert set(raw.seed)==set(seeds)
A={enc:dict(np.load(out/f'{enc}_oof.npz')) for enc in encs}
for k in ['ids','t','e','b','fold','w']:assert np.array_equal(A['Frozen'][k],A['Cox'][k])
boot={enc:np.load(out/f'{enc}_bootstrap.npz')['stats'] for enc in encs}
means=raw.groupby(keys+['seed'])[metrics+['AP','train_AUROC','train_C']].mean().reset_index()
def tests(data):
 T=data.set_index(keys+['seed'])
 result=[]
 for family,cols in [('LMDA',metrics[:3]),('MIUA',metrics[3:])]:
  comps=[('C6',enc,'C6',enc,m) for enc in encs for m in models[:-1]]+[('encoder','Cox',m,'Frozen',m) for m in models]
  for typ,enc,m,ref,r in comps:
   for met in cols:
    a=np.array([T.loc[(enc,m,s),met] for s in seeds]);b=np.array([T.loc[(ref,r,s),met] for s in seeds])
    res=ttest_rel(a,b,alternative='greater')
    diff=a-b
    t=diff.mean()/diff.std(ddof=1)*np.sqrt(10)
    assert np.isclose(res.statistic,t) and np.isclose(student.sf(t,9),res.pvalue)
    index=metrics.index(met)
    v=boot[enc][models.index(m),index]-boot[ref][models.index(r),index]
    result.append(dict(family=family+'_'+typ,metric=met,encoder=enc,model=m,ref_encoder=ref,ref=r,delta=v[0],low=np.percentile(v[1:],2.5),high=np.percentile(v[1:],97.5),paired_mean=diff.mean(),paired_sd=diff.std(ddof=1),wins=int((diff>0).sum()),t=t,df=9,p_raw=res.pvalue))
 R=pd.DataFrame(result)
 for label,g in R.groupby('family'):
  ix=g.p_raw.sort_values().index
  R.loc[ix,'p_Holm']=np.minimum(1,np.maximum.accumulate(R.loc[ix,'p_raw'].to_numpy()*np.arange(len(g),0,-1)))
 R['significant']=R.p_Holm<.05
 return R
test=tests(means);secondary=tests(pooled)
print(test.query("model=='C6' and (ref=='Image' or ref=='C7d' or ref=='C0')")[['encoder','ref','metric','delta','low','high','paired_mean','p_raw','p_Holm']].round(5).to_string(index=False))
print('Significant',test.query('significant')[['family','encoder','model','ref','metric','p_Holm']].to_string(index=False))
sd=folds.groupby(keys)[metrics].agg(['mean','std','min','max'])
sd.columns=['_'.join(k) for k in sd.columns]
byfold=raw.groupby(keys+['fold'])[metrics].agg(['mean','std'])
byfold.columns=['_'.join(k) for k in byfold.columns]
agg=[];screen=[];cal=[];eligibility=[]
for enc in encs:
 a=A[enc];t,e,b,w,fold=[a[x] for x in ['t','e','b','w','fold']]
 def cases(z):
  catch=np.zeros(len(e),bool)
  for f in range(4):
   ix=np.where(fold==f)[0]
   catch[ix]=rankdata(z[ix])/len(ix)>.8
  return catch&e
 base=cases(a['z'][:,0])
 for i,m in enumerate(models):
  z=a['z'][:,i];catch=cases(z)
  screen.append(dict(encoder=enc,model=m,hits=sum(catch),recovered=sum(catch&~base),lost=sum(~catch&base)))
  for rule,mask in [('historical',b),('time',e|(t>=3653))]:
   p,r,_=precision_recall_curve(e[mask],z[mask])
   eligibility.append(dict(encoder=enc,model=m,rule=rule,n=mask.sum(),events=e[mask].sum(),added=(mask&~b).sum(),removed=(b&~mask).sum(),binary_AUROC=100*roc_auc_score(e[mask],z[mask]),AUPRC=100*auc(r,p)))
  group=folds[(folds.encoder==enc)&(folds.model==m)]
  assert len(group)==4
  for j,h in enumerate(H):
   pr=a['risk'][:,i,j]
   cal.append(dict(encoder=enc,model=m,year=[5,10][j],predicted=100*pr.mean(),Brier=np.average(group['Brier'+str([5,10][j])],weights=group.n)))
  for met in metrics:
   x=means[(means.model==m)&(means.encoder==enc)][met]
   agg.append(dict(encoder=enc,model=m,metric=met,mean_seed=x.mean(),SD_seed=x.std(),MIUA_fold_SD=byfold.loc[(enc,m),met+"_mean"].std(),fold_mean=sd.loc[(enc,m),met+'_mean'],fold_SD=sd.loc[(enc,m),met+'_std']))
summary=ens.merge(pd.DataFrame(agg),on=keys+['metric'])
screen=pd.DataFrame(screen);cal=pd.DataFrame(cal)
plan=[]
for enc in encs:
 for f,r in enumerate(cfg[enc]):
  q=r.copy();params=q.pop('settings')
  j=q['adapt_trial']
  plan.append(dict(encoder=enc,fold=f,train_folds=','.join(str(k) for k in range(4) if k!=f),validation='None',adapt_image_lr=[1e-5,1e-4,3e-4][j],adapt_clinical_lr=[.001,.003,.01][j],**q,**params))
notes=[
'LMDA 2027 | Outer-fold replication. Error bars for patients, fold variation and random initialization are different quantities.',
'Frozen = pretrained BYOL. Cox = full supervised Cox encoder refitted inside the three outer training folds for every seed, ten epochs.',
'Image = initial CT. C0 = matched continuation. C7d = direct clinical only. C7q = query only. C7 = profile dropout. C6 = dropout + attention consistency.',
'All scores in percent except unscaled Brier scores and p-values. Gaps and contrasts in percentage points. One participant per row in pooled analysis.',
'Within each fold average checkpoint log risks, then average the resulting prediction for each patient over ten seeds. Concatenate four folds.',
'Pooled estimates use raw log risk. Pooled sensitivity uses per-model training z scores or within-fold ranks. Fold averages avoid cross-fold pairs.',
'Percentile 95% CIs from 5,000 paired participant bootstrap draws from all 3,654 people with replacement. Fixed training-fold IPCW and fixed scores.',
'AUC5 and AUC10: cumulative/dynamic AUC at 1826.25 and 3652.5 days. C: Harrell concordance. Censoring weights from corresponding training folds.',
'Binary AUROC, trapezoidal AUPRC and average precision (AP) use the historical 2,549-person subset. AP is provided for reproducibility.',
'Seed means = mean of four fold-specific metrics for each seed. SD_seed uses those ten observations. Fold_SD uses four seed-ensemble fold scores.',
'Seed tests apply one-sided paired t-tests (df=9) to ten matched seed means. Alternative = first model higher than reference. Raw and Holm p-values.',
'LMDA_C6: 5 contrasts x 3 endpoints x 2 encoders. LMDA_encoder: 6 models x 3 endpoints. MIUA repeats with binary AUROC and AUPRC (20 and 12).',
'Seed tests reflect algorithm variation on fixed data, not population inference. Pooled delta CIs and seed p-values address different estimands.',
'Pooled seed tests repeat using pooled predictions individually by seed as sensitivity only. No replacement of outlying seeds.',
'Brier uses seed-mean survival probabilities and fold-specific training weights, then size-weighted fold average. Screening selects top fifth of each fold.',
'Schedule E = median of three previously selected image centers within fold. Adaptation trial and center fixed from earlier B4. No inner training or HPO.',
'MIUA_fold_SD uses four averages of ten seed-specific scores per fold. Fold_SD uses four fold metrics after averaging predictions.',
'Binary eligibility compares the historical subset against all events plus noncases with at least 3,653 days. Fixed predictions, no refitting.',
'All output paths relative to MrOS_attention_exps/spatial_paper. Files with participant IDs are restricted to the workspace.'
]
sheets={'Overview':pd.DataFrame({'Definitions':notes}),'Summary':summary,'Seed tests':test,'Fold ensemble':folds,'Seed within fold':byfold.reset_index(),'All 480 runs':raw,'Seed means':means,'Pooled per seed':pooled,'Pooled seed tests':secondary,'Scale sensitivity':sens,'Screening':screen,'Calibration':cal,'Binary eligibility':pd.DataFrame(eligibility),'Schedules':pd.DataFrame(plan),'Seeds':pd.DataFrame({'order':range(1,11),'seed':seeds})}
with pd.ExcelWriter(out/'Ten_seed_results.xlsx',engine='openpyxl') as writer:
 for label,data in sheets.items():
  data.to_csv(out/(label.replace(' ','_')+'.csv'),index=False)
  data.to_excel(writer,sheet_name=label,index=False)
  ws=writer.sheets[label];ws.freeze_panes='C2' if label!='Overview' else 'A2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:
   h=col[0];h.font=Font(color='FFFFFF',bold=True);h.fill=PatternFill('solid',fgColor='18556D')
   ws.column_dimensions[h.column_letter].width=155 if label=='Overview' else (52 if h.value=='path' else max(15,len(h.value)+2))
   if label=='Overview':
    for cell in col[1:]:
     cell.alignment=openpyxl.styles.Alignment(wrap_text=True,vertical='center')
     ws.row_dimensions[cell.row].height=30
   for cell in col[1:]:
    if isinstance(cell.value,float):cell.number_format='0.0000E+00' if h.value.startswith('p_') else '0.000000' if h.value.startswith('Brier') or h.value.endswith('lr') else '0.000'
    if label.endswith('tests') and ws.cell(cell.row,len(data.columns)).value is True:cell.fill=PatternFill('solid',fgColor='E0F4EE')
book=openpyxl.load_workbook(out/'Ten_seed_results.xlsx',read_only=True)
assert all(book[k].max_row==len(df)+1 for k,df in sheets.items())
