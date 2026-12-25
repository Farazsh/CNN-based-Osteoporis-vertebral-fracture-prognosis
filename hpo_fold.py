"""Train one GPU using outer validation AUROC for exploratory early stopping."""
import csv,json,sys,os
from pathlib import Path
import numpy as np
import torch
from torch import nn
D=Path(sys.argv[2])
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
x,mask=pack(tr)
xm=(x*mask.unsqueeze(-1)).sum((0,1))/mask.sum()
xs=(((x-xm).square()*mask.unsqueeze(-1)).sum((0,1))/mask.sum()).sqrt().clamp_min(1e-5)
x.sub_(xm).div_(xs).clamp_(-6,6)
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
opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
print('fold gpu train_n events parameters',fold,os.environ.get('CUDA_VISIBLE_DEVICES'),tr.sum(),events.sum(),sum(p.numel() for p in net.parameters()),flush=True)
from copy import deepcopy
ref={r['SubjectID']:r for r in csv.DictReader((D.parent.parent/'figures_en/oof.csv').open())}
binary=np.array([ref[k]['cnn']=='True' for k in people])[te]
case=binary & (e[te]==1)
ctrl=binary & (e[te]==0)
assert case.sum()==e[te].sum()
v,vm=pack(te)
v.sub_(xm).div_(xs).clamp_(-6,6)
best=-1
curve=[]
history=[]
for step in range(100):
 opt.zero_grad(set_to_none=True)
 obj=loss(net(x,mask,tr))
 obj.backward()
 torch.nn.utils.clip_grad_norm_(net.parameters(),1,error_if_nonfinite=True)
 opt.step()
 history.append(obj.item())
 net.eval()
 with torch.no_grad():
  score=net(v,vm,te).cpu().numpy()
  diff=score[case,None]-score[ctrl]
  auc=float((diff>0).mean()+.5*(diff==0).mean())
 net.train()
 epoch=step+1
 curve.append([epoch,obj.item(),auc])
 if auc>best:
  best,chosen,state=auc,epoch,deepcopy(net.state_dict())
 if epoch-chosen>=12:break
net.load_state_dict(state)
np.savetxt(D/f'curve{fold}.csv',curve,delimiter=',',header='epoch,train_loss,outer_binary_auc',comments='')
print('selected',chosen,best,flush=True)
net.eval()
with torch.no_grad():
 fit=net(x,mask,tr)
 H0=(1/(tensor(times>=et[:,None])@fit.exp())).sum()
 z=net(v,vm,te)
 np.savez(D/f"traincheck{fold}.npz",time=times,event=events,score=fit.cpu().numpy())
 prob=-torch.expm1(-H0*z.exp())
 assert torch.isfinite(z).all() and torch.isfinite(prob).all()
torch.save(dict(state=net.state_dict(),fields=fields,impute=imp.tolist(),mean=mu.tolist(),std=sd.tolist(),ct_mean=xm,ct_sd=xs,H0=H0,loss=history,fold=fold,chosen=chosen,best_auc=best),D/f'fold{fold}.pt')
with (D/f'fold{fold}.csv').open('w') as f:
 w=csv.writer(f)
 w.writerow(['SubjectID','Dataset','event','time','log_hazard','risk10'])
 w.writerows(zip(np.array(list(people))[te],col('Dataset')[te].astype(int),e[te],t[te],z.tolist(),prob.tolist()))
print('complete',fold,history[-1])
