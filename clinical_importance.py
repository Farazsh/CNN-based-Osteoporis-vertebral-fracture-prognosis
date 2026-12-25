"""Trial 23 repeated permutation importance. Requires the same cache and cohort as hpo_fold.py."""
import csv,json,sys,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
D=Path('survival_outputs/attention_hpo/t023')
cfg=json.loads((D/'config.json').read_text())
d=cfg['dim']
grid,channels=(6,512) if cfg['layer']==2 else (3,1024)
N=grid**3
cache_dir=D.parent.parent/'attention_pilot' if grid==6 else D.parent
B=D.parent.parent/'extracted_features'
fields='GIAGE1 HWBMI XMMAXSQ FFHIP_EVER FFWST_EVER MHDIAB CARDIAC_ANY MUMEDOST TUDRPRWK TURSMOKE'.split()
fold=int(sys.argv[1])
torch.manual_seed(cfg['seed'])
def tensor(x):return torch.as_tensor(x,device='cuda',dtype=torch.float32)
src=Path(json.loads((B/'extraction_config.json').read_text())['labels'])
src=src.with_name(src.stem+'_baseline_extended.csv')
rows=list(csv.DictReader(src.open(),delimiter=';'))
meta=list(csv.DictReader((B/'metadata.csv').open()))
assert len(rows)==len(meta)
people={}
for j,(r,m) in enumerate(zip(rows,meta)):
 assert all(r[k]==m[k] for k in ['Filename','SubjectID','Vertebra'])
 if float(r['TimeToFrax'])<=0:continue
 prev,pair=people.setdefault(r['SubjectID'],(r,[-1,-1]))
 assert all(prev[k]==r[k] for k in fields+['Dataset','TimeToFrax','IF10SQ1'])
 l=['L1','L2'].index(r['Vertebra'])
 assert pair[l]==-1
 pair[l]=j
data,pairs=zip(*people.values())
pairs=np.array(pairs)
def col(k):return np.array([float(r[k] or 'nan') for r in data])
tr=col('Dataset')!=fold
te=~tr
t=np.minimum(col('TimeToFrax'),3653)
e=col('IF10SQ1')
assert len(t)==3654 and e.sum()==92 and e[te].sum()==[22,23,23,24][fold]
raw=np.stack([col(k) for k in fields],1)
miss=np.isnan(raw)
imp=np.array([np.nanmedian(a) if k in ['GIAGE1','HWBMI','TUDRPRWK'] else np.bincount(a[np.isfinite(a)].astype(int)).argmax() for k,a in zip(fields,raw[tr].T)])
raw=np.where(miss,imp,raw)
raw[:,8]=np.log1p(raw[:,8])
mu,sd=raw[tr,:9].mean(0),raw[tr,:9].std(0)
c=tensor((raw[:,:9]-mu)/sd)
sm=tensor(raw[:,9]).long()
missing=tensor(miss)
# Efron denominators, one row per event, including all ties in the risk set.
times=t[tr]
events=e[tr]==1
et=times[events]
frac=np.array([(et[:i]==v).sum()/(et==v).sum() for i,v in enumerate(et)])
weights=tensor((times>=et[:,None]).astype(float)-frac[:,None]*((times==et[:,None])&events))
def loss(z):
 z=z-z.max().detach()
 return ((weights@z.exp()).log()-z[events]).mean()
# Keep CT tokens ordered by vertebral level. Padded locations never attend.
cache=np.concatenate([np.load(cache_dir/f'part{i}.npy') for i in range(4)])
assert len(cache)==len(rows)
def pack(which):
 ix=pairs[which]
 mask=tensor(ix>=0).bool().repeat_interleave(N,1)
 return tensor(cache[ix.clip(min=0)].reshape(len(ix),2*N,channels)),mask
pos=torch.cartesian_prod(tensor([-1,1]),*[torch.linspace(-1,1,grid,device='cuda')]*3)
class Fusion(nn.Module):
 def __init__(self):
  super().__init__()
  self.proj=nn.Linear(channels,d,bias=False)
  self.coord=nn.Linear(4,d,bias=False)
  self.emb=nn.ModuleList([nn.Linear(1,d) for _ in range(9)])
  self.smoke=nn.Embedding(3,d)
  self.na=nn.Parameter(torch.zeros(10,d))
  self.drop=nn.Dropout(cfg['dropout'])
  self.head=nn.Linear(d+9+2,1,bias=False)
  self.norm=nn.LayerNorm(d) if cfg['norm'] else nn.Identity()
  self.channel=nn.Dropout(cfg['image_dropout'])
  self.gate=nn.Linear(d,1,bias=False) if cfg['weighted'] else None
 def forward(self,x,valid,idx):
  if self.training and self.channel.p:
   x=x*self.channel(x.new_ones((len(x),1,channels)))
  z=self.norm(self.proj(x)+self.coord(pos))
  q=torch.stack([f(c[idx,j:j+1]) for j,f in enumerate(self.emb)]+[self.smoke(sm[idx])],1)
  q=q+missing[idx,:,None]*self.na
  logits=(q@z.transpose(1,2))/(d**.5)
  a=logits.masked_fill(~valid[:,None,:],-torch.inf).softmax(-1)
  att=a@z
  ct=att.mean(1) if self.gate is None else (self.gate(att).softmax(1)*att).sum(1)
  direct=torch.cat([c[idx],nn.functional.one_hot(sm[idx],3)[:,1:].float()],1)
  return self.head(torch.cat([self.drop(ct),direct],1)).flatten()
net=Fusion().cuda()
out=D.parent/'importance'
out.mkdir(parents=True, exist_ok=True)
ref={r['SubjectID']:r for r in csv.DictReader((B.parent/'figures_en/oof.csv').open())}
ids=np.array(list(people))[te]
binary=np.array([ref[k]['cnn']=='True' for k in ids])
ev=e[te]==1
ts=t[te]
auc_pairs=np.where((ev & binary)[:,None] & (~ev & binary)[None,:])
c_pairs=np.where(ev[:,None] & ((ts[:,None]<ts[None,:])|((ts[:,None]==ts[None,:])&~ev[None,:])))
def metric(score,pairs,tol):
 delta=score[pairs[0]]-score[pairs[1]]
 return ((delta>tol).sum()+0.5*(delta.abs()<=tol).sum())/delta.numel()
def evaluate():
 z=net(v,vm,te).double()
 return torch.stack([metric(z,auc_pairs,0),metric(z,c_pairs,1e-8)])
v,vm=pack(te)
saved=(c[te].clone(),sm[te].clone(),missing[te].clone())
with torch.inference_mode(),(out/f'fold{fold}.csv').open('w') as f:
 w=csv.writer(f)
 w.writerow(['fold','seed','field','repeat','baseline_auc','baseline_c','drop_auc_pp','drop_c_pp'])
 for run in ['t023','t023_s123','t023_s2026']:
  folder=D.parent/run
  ck=torch.load(folder/f'fold{fold}.pt',map_location='cuda',weights_only=True)
  net.load_state_dict(ck['state']);net.eval()
  assert ck['fields']==fields and np.allclose(ck['mean'],mu)
  if run=='t023':v.sub_(ck['ct_mean']).div_(ck['ct_sd']).clamp_(-6,6)
  pred=list(csv.DictReader((folder/f'fold{fold}.csv').open()))
  assert list(ids)==[r['SubjectID'] for r in pred]
  np.testing.assert_allclose(net(v,vm,te).cpu().numpy(),[float(r['log_hazard']) for r in pred],atol=1e-5)
  base=evaluate()
  row=list(csv.DictReader((folder/'metrics.csv').open()))[fold]
  np.testing.assert_allclose(base.cpu().numpy(),[float(row[k]) for k in ['binary_auc','harrell_c']],atol=1e-7)
  # Cache the fixed image projection and batch all 100 shuffles.
  assert net.gate is None
  z=net.norm(net.proj(v)+net.coord(pos))
  q=torch.stack([fn(c[te,k:k+1]) for k,fn in enumerate(net.emb)]+[net.smoke(sm[te])],1)+missing[te,:,None]*net.na
  direct=torch.cat([c[te],nn.functional.one_hot(sm[te],3)[:,1:].float()],1)
  def attend(query):
   logits=query@z.transpose(1,2)/(d**.5)
   return logits.masked_fill(~vm[:,None,:],-torch.inf).softmax(-1)@z
  att=attend(q)
  pairs=[c_pairs,auc_pairs]
  for j,name in enumerate(fields):
   rng=np.random.default_rng(20261222+fold)
   perms=[]
   for rep in range(100):
    for sub in [np.arange(len(ids)),np.flatnonzero(binary)]:
     perm=np.arange(len(ids));perm[sub]=rng.permutation(sub)
     perms.append(perm)
   perm=torch.tensor(np.array(perms).T,device='cuda')
   new=attend(q[perm,j])
   vals=[]
   for start in range(0,200,20):
    block=att[:,None].expand(-1,20,-1,-1).clone()
    block[:,:,j]=new[:,start:start+20]
    direct_block=direct[:,None].expand(-1,20,-1).clone()
    sl=slice(j,j+1 if j<9 else 11)
    direct_block[:,:,sl]=direct[perm[:,start:start+20],sl]
    vals.append(net.head(torch.cat([block.mean(2),direct_block],2)).squeeze(-1))
   predmat=torch.cat(vals,1).double()
   scores=[]
   for off,(left,right) in enumerate(pairs):
    mat=predmat[:,off::2]
    tol=1e-8 if off==0 else 0
    delta=mat[left]-mat[right]
    scores.append(((delta>tol).sum(0)+.5*(delta.abs()<=tol).sum(0))/len(left))
   scores=torch.stack(scores[::-1],1)
   for rep,drop in enumerate(((base-scores)*100).tolist()):
    w.writerow([fold,json.loads((folder/'config.json').read_text())['seed'],name,rep,*base.tolist(),*drop])
  print(run,base.tolist(),flush=True)
