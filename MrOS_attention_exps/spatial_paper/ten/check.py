"""Integrity checks on exported results, independently from table generation."""
from metrics import *
from scipy.stats import t
from openpyxl import load_workbook
import hashlib
def read(k):return pd.read_csv(out/(k+'.csv'),float_precision='round_trip')
assert len(set(seeds))==10 and all(len(str(v))==10 for v in seeds)
raw=read('All_480_runs')
T=read('Seed_tests')
S=read('Summary')
assert T.groupby('family').size().to_dict()=={'LMDA_C6':30,'LMDA_encoder':18,'MIUA_C6':20,'MIUA_encoder':12}
assert raw.groupby(['encoder','model','seed']).size().eq(4).all()
assert raw.groupby(['encoder','model','fold']).size().eq(10).all()
assert not S.isnull().any().any()
for col in ['train_C','train_AUROC','AUC5','AUC10','C','binary_AUROC','AUPRC']:
 assert raw[col].between(0,100).all()
for enc in encs:
 a=np.load(out/f'{enc}_oof.npz')
 assert len(set(a['ids']))==3654
 assert a['individual'].shape==(3654,10,6)
 assert a['e'].sum()==92 and (a['e']&(a['t']<=H[0])).sum()==44
 for k in range(4):
  assert len(set(raw[(raw.fold==k)&(raw.encoder==enc)].seed))==10
  for i,s in enumerate(seeds):
   folder=root/enc/f'fold{k}'/str(s)
   for j,m in enumerate(models):
    b=np.load(folder/f'{m}.npz')
    np.testing.assert_array_equal(b['z'],a['individual'][a['fold']==k,i,j])
    assert len(set(b['train_ids'])|set(b['ids']))==3654
   if enc=='Cox':
    meta=json.loads((folder/'encoder/done.json').read_text())
    assert meta['train']==len(b['train_ids']) and meta['events']==sum(b['events'])
  assert len(np.unique(a['individual'][a['fold']==k,:,0],axis=1).T)==10
 for j,m in enumerate(models):
  r=S[(S.encoder==enc)&(S.model==m)]
  for met in metrics:
   row=r[r.metric==met].iloc[0]
   sub=raw[(raw.encoder==enc)&(raw.model==m)]
   np.testing.assert_allclose([row.mean_seed,row.SD_seed,row.MIUA_fold_SD],[sub[met].mean(),sub.groupby('seed')[met].mean().std(),sub.groupby('fold')[met].mean().std()])
for fam,g in T.groupby('family'):
 sorted_p=sorted(g.p_raw)
 for a in g.itertuples():
  def paired(enc,m):
   return raw[(raw.encoder==enc)&(raw.model==m)].groupby('seed')[a.metric].mean()
  v=paired(a.encoder,a.model)-paired(a.ref_encoder,a.ref)
  p=t.cdf(-v.mean()/v.sem(),9)
  adj=min(1,max((len(g)-i)*x for i,x in enumerate(sorted_p) if x<=a.p_raw))
  np.testing.assert_allclose([p,adj],[a.p_raw,a.p_Holm],rtol=1e-8,atol=1e-14)
  def score(enc,m):return S[(S.encoder==enc)&(S.model==m)&(S.metric==a.metric)].estimate.item()
  assert abs(a.delta-score(a.encoder,a.model)+score(a.ref_encoder,a.ref))<1e-9
book=load_workbook(out/'Ten_seed_results.xlsx',read_only=True)
assert book['All 480 runs'].max_row==481 and book['Seed tests'].max_row==81
with (out/'checksums.sha256').open('w') as f:
 for x in sorted([root/'plan.json',*root.glob('*.py'),*out.glob('*.csv'),*out.glob('*.xlsx'),*out.glob('*bootstrap.npz')]):
  print(hashlib.sha256(x.read_bytes()).hexdigest(),x,file=f)
print('Verified all 480 test predictions, 40 encoder fits, 60 pooled estimates, 80 primary paired tests and Holm corrections.')
