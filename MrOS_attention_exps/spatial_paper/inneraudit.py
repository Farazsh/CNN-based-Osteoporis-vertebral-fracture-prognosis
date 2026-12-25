from audit import *
r=[]
for p in sorted(Path('internal').glob('*/*/*/summary.json')):
 a=json.loads(p.read_text());z=np.load(p.parent/'validation.npz');i=a['inner']
 assert set(ref.loc[z['train_ids']].Dataset)==set(map(int,a['development'].split(',')))
 assert set(ref.loc[z['ids']].Dataset)=={a['outer'] if i is None else i}
 assert not set(z['train_ids'])&set(z['ids'])
 e,t,s,b=z['e'],z['t'],z['z'],z['cnn']
 assert abs(a['val_auc']-roc_auc_score(e[b],s[b]))<1e-7 and abs(a['val_c']-concordance_index_censored(e,t,s)[0])<1e-7
 aa=pd.read_csv(a['epoch_log'])
 if i is None:
  assert aa.val_auc.count()==1 and int(np.median([json.loads(f.read_text())['epoch'] for f in p.parent.parent.glob('inner*/summary.json')]))==a['epoch']
 else:assert aa.val_auc.idxmax()+1==a['epoch']
 a.update(stage='Outer refit' if i is None else 'Inner',n=len(t),events=e.sum())
 r.append(a)
assert len(r)==336
pd.DataFrame(r).to_csv('internal.csv',index=False)
