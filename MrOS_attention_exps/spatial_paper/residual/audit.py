from pathlib import Path
import numpy as np,pandas as pd,json
root=Path('residual')
out=root/'results';out.mkdir(exist_ok=True)
choice=[];audit=[];search=[]
for d in sorted(root.glob('*/P*/*/outer?')):
 enc,phase,name,fold=d.parts[1:];fold=int(fold[-1])
 read=lambda p:json.loads(p.read_text())
 selected=read(d/'locked.json')
 rows=read(d/'search.json')
 assert selected['trial'] in [0,1,2]
 fixed=name.startswith('C') and name!='Continue'
 if fixed:
  assert selected==read(root/enc/'P3/B4'/d.name/'locked.json')
 else:assert selected==max(rows,key=lambda a:a['auc'])
 entry=dict(encoder=enc,phase=phase,model=name,fold=fold)
 check={}
 for p in list(d.glob('inner*/*/*/done.json'))+list(d.glob('outer/*/done.json')):
  runs=read(p);r=runs[0]
  stage=p.relative_to(d).parts[0];held=fold if stage=='outer' else int(stage[-1])
  assert set(r['train'])==set('0123')-{str(fold),str(held)}
  log=np.loadtxt(p.parent/'epochs.csv',skiprows=1,delimiter=',',ndmin=2)
  assert np.isfinite(log).all() and len(log)==max(x['end'] for x in runs)
  assert (p.parent/'traj.pt').stat().st_size>1000
  if stage=='outer':
   assert r['trial']==selected['trial'] and r['center']==selected['center']
   assert (p.parent/'scores.npz').exists()
  else:
   for run in runs:check.setdefault((run['trial'],run['center']),[]).append(run['auc'])
  audit.append(dict(**entry,stage=stage,train=r['train'],held=held,seed=r['seed'],trial=r['trial'],epochs=len(log),folder=r['path']))
 for r in rows:
  vals=check[r['trial'],r['center']]
  assert len(vals)==9 and np.isclose(np.mean(vals),r['auc'])
  flag=r['trial']==selected['trial'] and r['center']==selected['center']
  search.append(dict(**entry,trial=r['trial'],center=r['center'],inner_auc=100*r['auc'],selected=flag))
  if flag:choice.append(dict(**entry,trial=r['trial'],center=r['center'],inner_auc=100*r['auc'],locked_to_B4=fixed))
a=pd.DataFrame(audit);print(a.groupby(['encoder','phase']).size())
assert (a[a.stage=='outer'].groupby(['encoder','model']).size()==12).all()
for k,x in [('audit',audit),('selection',choice),('search',search)]:pd.DataFrame(x).to_csv(out/f'{k}.csv',index=False)
