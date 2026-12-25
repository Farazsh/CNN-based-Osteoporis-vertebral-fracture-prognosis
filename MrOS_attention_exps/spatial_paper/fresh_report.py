from pathlib import Path
import numpy as np,pandas as pd,json
from openpyxl.styles import Font,PatternFill
root=Path('fresh')
read=lambda p:json.loads(p.read_text())
grid=read(root/'outer0/grid.json')
assert all(read(p)==grid for p in root.glob('outer*/grid.json'))
runs=pd.DataFrame([read(p) for p in sorted(root.glob('outer*/*/*/*/*/result.json'))])
runs[['auc','C']]*=100
I=runs[runs.inner.notna()].copy()
O=runs[runs.inner.isna()].copy()
K=['fold','model','trial']
assert len(I)==864 and len(O)==24 and not I.duplicated(K+['inner','seed']).any()
assert (I.fold!=I.inner).all() and (I.groupby(K).size()==9).all()
assert not O.duplicated(['fold','model','seed']).any()
G=pd.DataFrame(grid).rename_axis('trial').reset_index()
summary=I.groupby(K).agg(inner_auc=('auc','mean'),inner_C=('C','mean'),median_peak=('peak','median')).reset_index().merge(G)
summary['rank']=summary.groupby(['fold','model']).inner_auc.rank(method='first',ascending=False)
chosen=summary[summary['rank']==1]
assert len(chosen.merge(O,on=K))==24
for r in O.itertuples():
 v=I[(I.fold==r.fold)&(I.model==r.model)&(I.seed==r.seed)&(I.trial==r.trial)]
 assert v.peak.median()==r.E and max(1,round(2*r.E/3))==r.start and np.ceil(1.5*r.E)==r.epochs
 assert read(root/f'outer{r.fold}'/'locked.json')['winners'][r.model]['trial']==r.trial
rng=np.random.default_rng(20261222)
out=[];metrics=[];ids=[]
for f in range(4):
 data={}
 for row in O[O.fold==f].itertuples():
  d=dict(np.load(Path(row.path)/'scores.npz'))
  assert np.array_equal(d['window'].mean(0),d['z'])
  old=np.load(f'ensemble/outer{f}/{row.model}_{row.seed}/refit/ensemble.npz')
  for key in ['ids','e','t','cnn']:assert np.array_equal(d[key],old[key])
  data[row.model,row.seed]={'Fresh':d['z'],'Previous':old['Wide']}
 ids.extend(d['ids'])
 e,t,c=d['e'],d['t'],d['cnn']
 n=len(t)
 w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=2000)])
 for label,mask,tol in [('auc',(e&c)[:,None]&(~e&c)[None,:],0),('C',e[:,None]&((t[:,None]<t)|((t[:,None]==t)&~e)),1e-8)]:
  l,r=np.where(mask);vectors={'den':np.ones(len(l))}
  for m in ['Image','Free']:
   for method in ['Fresh','Previous']:
    arr=[]
    for seed in [42,123,2026]:
     z=data[m,seed][method].astype(float)
     diff=z[l]-z[r];val=(diff>tol)+.5*(abs(diff)<=tol)
     arr.append(val)
     metrics.append([m,method,f,seed,label,val.mean()*100])
    vectors[m+method]=np.mean(arr,0)
  scores=np.vstack(list(vectors.values()))
  y=np.vstack([(v[:,l]*v[:,r])@scores.T for v in np.array_split(w,40)])
  table=pd.DataFrame(y/y[:,0:1]*100,columns=vectors.keys())
  for a,b in [('FreeFresh','ImageFresh'),('FreePrevious','ImagePrevious'),('FreeFresh','FreePrevious'),('ImageFresh','ImagePrevious')]:
   out.append([label,a+' minus '+b,f,(table[a]-table[b]).to_numpy()])
assert len(ids)==len(set(ids))==3654
intervals=[]
for keys,g in pd.DataFrame(out,columns=['metric','contrast','fold','diff']).groupby(['metric','contrast']):
 x=np.mean(g['diff'].tolist(),axis=0)
 intervals.append([*keys,x[0],*np.percentile(x[1:],[2.5,97.5])])
ci=pd.DataFrame(intervals,columns=['metric','contrast','delta_pp','low','high'])
cols=['model','method','fold','seed']
m=pd.DataFrame(metrics,columns=cols+['metric','value']).pivot(index=cols,columns='metric',values='value').reset_index()
def check(a,b):
 keys=['model','fold','seed']
 for k in ['auc','C']:np.testing.assert_allclose(a.sort_values(keys)[k],b.sort_values(keys)[k],atol=1e-7)
check(m[m.method=='Fresh'],O)
old=pd.read_csv('ensemble/Runs.csv').rename(columns={'Model':'model','Seed':'seed','AUC':'auc','Fold':'fold'})
check(m[m.method=='Previous'],old[(old.Method=='Wide')&old.model.isin(['Free','Image'])])
folds=m.groupby(cols[:-1])[['auc','C']].mean().reset_index()
means=folds.groupby(cols[:2]).agg(AUROC=('auc','mean'),AUROC_SD=('auc','std'),Harrell_C=('C','mean'),C_SD=('C','std')).reset_index()
print(means.round(3),ci.round(3),folds[folds.method=='Fresh'].round(3),sep='\n')
print(chosen[['model','fold','trial','dim','heads','lr','inner_auc']])
notes="""Fresh inner HPO on frozen BYOL SE-ResNet50 layer 3 tokens. Free denotes anchored patient-specific attention with a direct clinical term.
Image uses a participant-independent query and no clinical score. This contrast includes direct clinical effects and attention conditioning.
Four outer folds. Each of three remaining folds serves once as inner validation, with two for training. Grouped by participant.
Twelve fresh candidates shared between models and folds. Randomized balanced levels with generator seed 41127. See Grid.
Training-only imputation and standardization. Cox objective, AdamW, full batch, gradient norm cap 1, 100 epochs maximum, patience 12.
Each model and outer fold selects one candidate by mean peak inner AUROC across 3 folds x seeds 42, 123, 2026. Earliest trial wins ties.
Selection targets peak AUROC. Wide averaging is fixed for outer refits and was not optimized on inner predictions.
E per seed is the median peak epoch of the selected trial across three inner folds. Refit from scratch on all three development folds.
Mean Cox log risk from max(1, round(2E/3)) through ceil(1.5E), inclusive. Outer outcomes used for final evaluation only in this run.
Previous uses the earlier exploratory settings with nested epoch selection and the identical wide rule. It is a historical comparator.
AUROC on 2549 MrOS-CNN participants. Harrell C on 3654 MrOS-Full participants with 92 events. All scores in percent.
Mean across seeds within fold, then mean and sample SD across four folds. Outer folder names use zero-based indices.
Paired 95% percentile intervals from 2000 participant bootstraps within folds. Seeds share resamples. Conditional on fitted predictions.
This development cohort informed the original architecture and averaging strategy. These results do not replace independent testing.
Use bash fresh.sh from spatial_paper. Each run folder contains epochs.csv and trajectory.pt. State index 0 is epoch 1.
Outer scores.npz contains participant-level predictions and the checkpoint window. locked.json records selections before outer refitting.""".splitlines()
(root/'README.txt').write_text('\n'.join(notes))
sheets={'Summary':means,'Paired':ci,'Outer folds':folds,'Selected':chosen.sort_values(['model','fold']),'Outer refits':O.drop(columns=['inner','peak']),'Comparison':m,'Ranking':summary.sort_values(['model','fold','rank']),'Grid':G,'Inner fits':I,'Guide':pd.DataFrame({'Protocol':notes})}
with pd.ExcelWriter(root/'Nested_HPO.xlsx',engine='openpyxl') as w:
 for name,x in sheets.items():
  x.to_csv(root/(name+'.csv'),index=False)
  x.to_excel(w,sheet_name=name,index=False)
  ws=w.sheets[name];ws.freeze_panes='B2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:
   h=col[0];h.font=Font(color='FFFFFF',bold=True);h.fill=PatternFill('solid',fgColor='15516D')
   ws.column_dimensions[h.column_letter].width=170 if name=='Guide' else max(13,min(54,max(len(str(c.value)) for c in col)+3))
   for cell in col[1:]:
    if isinstance(cell.value,float):cell.number_format='0.000000' if h.value in ['lr','wd'] else '0.000'
import openpyxl
wb=openpyxl.load_workbook(root/'Nested_HPO.xlsx',read_only=True)
assert all(wb[k].max_row==len(x)+1 for k,x in sheets.items())
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(10,7),sharey=True)
for ax,model,title in zip(axes,['Image','Free'],['Image-only','Patient-specific anchored attention']):
 a=summary[summary.model==model].pivot(index='trial',columns='fold',values='inner_auc')
 delta=a-a.max()
 ax.imshow(delta.to_numpy(),vmin=-4,vmax=0,cmap='Blues_r',aspect='auto')
 for j in range(4):
  for i in range(12):
   win=delta.loc[i,j]==0
   ax.text(j,i,f'{a.loc[i,j]:.2f}',color='white' if delta.loc[i,j]<-2 else '#132135',ha='center',va='center',weight='bold' if win else 'normal')
   if win:ax.add_patch(plt.Rectangle((j-.46,i-.46),.92,.92,fill=False,lw=2,color='#C25400'))
 ax.set_xticks(range(4),[f'Fold {j}' for j in range(4)])
 ax.set_yticks(range(12),[f'Trial {j:02}' for j in range(12)])
 ax.set_title(title,pad=12)
fig.suptitle('Mean peak inner AUROC (%) by held-out outer fold',fontsize=16,y=.97)
fig.text(.5,.04,'Outlined cells won the inner search. Darker cells are farther below the winner (scale capped at 4 pp).',ha='center')
fig.subplots_adjust(top=.85,bottom=.12)
fig.savefig(root/'Inner_search.pdf')
