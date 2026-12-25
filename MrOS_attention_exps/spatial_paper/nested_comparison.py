from pathlib import Path
import numpy as np,pandas as pd,json
from openpyxl.styles import Font, PatternFill
out=Path('nested_ft')
def read(p):return json.loads(p.read_text())
grid=read(Path('fresh/outer0/grid.json'))
data={};logs=[];trials=[];refits=[]
for encoder,root in [('Pretrained',Path('fresh')),('Cox-tuned',out)]:
 for p in root.glob('gap/*.json'):
  logs.extend(dict(**r,encoder=encoder) for r in read(p) if r['method']=='wide')
 for f in range(4):
  folder=root/f'outer{f}'
  assert read(folder/'grid.json')==grid
  winners=read(folder/'locked.json')['winners']
  for m in ['Image','Free']:
   means=[]
   for j in range(12):
    path=folder/m/f'c{j:02}'
    inner=[read(p) for p in path.glob('*/inner*/result.json')]
    assert len(inner)==9 and {(r['seed'],r['inner']) for r in inner}=={(s,i) for s in [42,123,2026] for i in range(4) if i!=f}
    assert all(r['fold']==f and r['trial']==j and r['model']==m for r in inner)
    means.append(np.mean([r['auc'] for r in inner]))
    trials.append(dict(encoder=encoder,model=m,fold=f,trial=j,inner_auc=means[-1]*100,selected=j==winners[m]['trial'],**grid[j]))
   assert np.argmax(means)==winners[m]['trial']
   j=int(np.argmax(means))
   for s in [42,123,2026]:
    p=folder/m/f'c{j:02}'/str(s)
    r=read(p/'refit/result.json')
    E=int(np.median([read(x)['peak'] for x in p.glob('inner*/result.json')]))
    assert E==r['E'] and r['start']==max(1,round(2*E/3)) and r['epochs']==np.ceil(1.5*E)
    a=dict(np.load(p/'refit/scores.npz'))
    assert np.array_equal(a['z'],a['window'].mean(0))
    data[f,encoder,m,s]=a
    refits.append(dict(encoder=encoder,**r))
x=pd.DataFrame(logs)
keys=['encoder','model','fold','seed','trial','E']
d=x.pivot(index=keys,columns='group',values=['AUC','C'])
d.columns=['_'.join(k) for k in d.columns]
d=d.reset_index()
assert len(d)==48
for k in ['AUC','C']:d[k+'_gap']=d[k+'_train']-d[k+'_test']
cols=['AUC_train','AUC_test','AUC_gap','C_train','C_test','C_gap']
folds=d.groupby(keys[:3])[cols].mean()
summ=folds.groupby(keys[:2]).agg(['mean','std'])
summ.columns=['_'.join(k) for k in summ.columns]
print(summ.round(3).to_string())
print(folds.round(2).to_string())
rng=np.random.default_rng(41127)
ci={};seen=set()
for f in range(4):
 a=data[f,'Pretrained','Image',42]
 for k,b in data.items():
  if k[0]==f:assert all(np.array_equal(a[v],b[v]) for v in ['ids','cnn','t','e'])
 assert not seen.intersection(a['ids']);seen.update(a['ids'])
 e,t,c=a['e'],a['t'],a['cnn'];n=len(e)
 w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=2000)])
 for metric,mask,tol in [('AUC',(e&c)[:,None]&(~e&c)[None,:],0),('C',e[:,None]&((t[:,None]<t)|((t[:,None]==t)&~e)),1e-8)]:
  l,r=np.where(mask);vec={'den':np.ones(len(l))}
  for enc in ['Pretrained','Cox-tuned']:
   for m in ['Free','Image']:
    arr=[]
    for s in [42,123,2026]:
     z=data[f,enc,m,s]['z'].astype(float);v=z[l]-z[r]
     arr.append((v>tol)+.5*(abs(v)<=tol))
     val=d[(d.fold==f)&(d.model==m)&(d.encoder==enc)&(d.seed==s)][metric+'_test'].item()
     assert abs(arr[-1].mean()*100-val)<1e-7
    vec[enc+' '+m]=np.mean(arr,0)
  V=np.vstack(list(vec.values()))
  y=np.vstack([(v[:,l]*v[:,r])@V.T for v in np.array_split(w,40)])
  table=pd.DataFrame(y/y[:,0:1]*100,columns=vec.keys())
  for one,two in [('Pretrained Free','Pretrained Image'),('Cox-tuned Free','Cox-tuned Image'),('Cox-tuned Free','Pretrained Free'),('Cox-tuned Image','Pretrained Image')]:
   ci.setdefault((metric,one,two),[]).append((table[one]-table[two]).to_numpy())
assert len(seen)==3654
intervals=[]
for k,v in ci.items():
 z=np.mean(v,0)
 intervals.append([*k,z[0],*np.percentile(z[1:],[2.5,97.5])])
intervals=pd.DataFrame(intervals,columns=['Metric','First','Minus','Delta pp','Lower','Upper'])
print(intervals.round(3).to_string(index=False))
notes="""Image = image-only attention. Free = patient-specific anchored cross-attention plus direct linear clinical score.
Four outer folds and three inner folds. Inner HPO selects the highest mean peak binary AUROC over three seeds and three validation folds.
Held-out here means the outer development fold, not an external or hidden test. Prior development informed the model family and averaging rule.
Pretrained branch reuses fresh nested runs. New branch fully updates BYOL SE-ResNet50 with Cox loss for 10 fixed epochs per training subset.
Encoder settings fixed without another encoder search. AdamW LR 1e-5, layer decay .8, head LR .001, weight decay .01, dropout .4, seed 42.
The six two-fold and four three-fold training subsets have separate encoders. Feature extraction and attention training use frozen encoder weights.
Same 12 attention trials, training-only scaling and imputation, seeds 42/123/2026, 100 epochs maximum and patience 12.
Wide averages attention log risks from max(1, round(2E/3)) through ceil(1.5E). E is the per-seed median inner peak epoch.
Metrics are percentages. Binary 10-year AUROC on MrOS-CNN (2549), Harrell C on MrOS-Full (3654 including 92 fractures).
Scores are averaged over seeds within each outer fold, then summarized by four-fold mean and sample SD. Gap = train minus held-out, pp.
Paired 95% intervals from 2000 within-fold participant resamples with identical weights for all predictions. Conditional on fitted models.
Encoder keys list the training folds. Reproduce from spatial_paper with bash nested_all.sh, retaining the original fresh pretrained runs.""".splitlines()
encs=[read(p) for p in sorted(out.glob('enc/*/done.json'))]
assert len(encs)==10
encs=pd.DataFrame([dict(training_folds=r['folds'],n=r['train'],events=r['events'],epochs=len(r['curve']),**r['cfg']) for r in encs])
ref=pd.DataFrame(refits)
detail=d.merge(ref[keys+['start','epochs','train_n','eval_n','path']],on=keys,validate='one_to_one')
T=pd.DataFrame(trials)
book={'Summary':summ.reset_index(),'Paired differences':intervals,'Fold scores':folds.reset_index(),'Selected':T[T.selected],'Wide runs':detail,'Search':T,'Encoders':encs,'Guide':pd.DataFrame({'Protocol':notes})}
with pd.ExcelWriter(out/'Nested_comparison.xlsx',engine='openpyxl') as writer:
 for label,tbl in book.items():
  tbl.to_csv(out/(label+'.csv'),index=False)
  tbl.to_excel(writer,sheet_name=label,index=False)
  ws=writer.sheets[label];ws.freeze_panes='C2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:
   h=col[0];h.font=Font(color='FFFFFF',bold=True);h.fill=PatternFill('solid',fgColor='18556D')
   ws.column_dimensions[h.column_letter].width=170 if label=='Guide' else max(15,min(55,max(len(str(c.value)) for c in col)+3))
   for cell in col[1:]:
    if isinstance(cell.value,float):cell.number_format='0.000000' if h.value in ('lr','wd','head_lr') else '0.00'
import openpyxl
wb=openpyxl.load_workbook(out/'Nested_comparison.xlsx',read_only=True)
assert all(wb[k].max_row==len(v)+1 for k,v in book.items())
