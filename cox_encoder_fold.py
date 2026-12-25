"""One full-cohort Efron update per epoch via embedding gradient replay."""
import os,sys,time,json,csv,hashlib
from pathlib import Path
import numpy as np
from load_seresnet50 import torch,nn,load_seresnet50,default_checkpoint
D=Path(sys.argv[1]); fold=int(sys.argv[2]); root=D.parent
cfg=json.loads((D/'config.json').read_text())
src=json.loads((root/'source.json').read_text())
assert hashlib.sha256(Path(src['labels']).read_bytes()).hexdigest()==src['sha256']
assert hashlib.sha256(default_checkpoint().read_bytes()).hexdigest()==src['checkpoint']
rows=list(csv.DictReader(open(src['labels']),delimiter=';'))
ref={r['SubjectID']:r for r in csv.DictReader((root.parent/'figures_en/oof.csv').open())}
people={}
for j,r in enumerate(rows):
 if float(r['TimeToFrax'])<=0:continue
 key=r['SubjectID']
 assert all(float(r[k])==float(ref[key][k]) for k in ['Dataset','IF10SQ1','TimeToFrax'])
 pair=people.setdefault(key,{})
 assert r['Vertebra'] in ['L1','L2'] and r['Vertebra'] not in pair
 pair[r['Vertebra']]=j
assert set(people)==set(ref) and len(people)==3654
torch.manual_seed(42)
device='cuda'
def gpu(a):return torch.as_tensor(a,device=device)
def cohort(test):
 ids=[k for k in people if (int(ref[k]['Dataset'])==fold)==test]
 patches=[];indices=[]
 for k in ids:
  ps=list(people[k].values())
  indices.append([len(patches),len(patches)+1 if len(ps)==2 else -1])
  patches+=ps
 t=np.array([min(3653,float(ref[k]['TimeToFrax'])) for k in ids])
 e=np.array([bool(int(ref[k]['IF10SQ1'])) for k in ids])
 binary=np.array([ref[k]['cnn']=='True' for k in ids])
 return ids,gpu(patches),gpu(indices),t,e,binary
tr,va=cohort(False),cohort(True)
assert not set(tr[0])&set(va[0]) and va[4].sum()==[22,23,23,24][fold]
t,e=tr[3:5]; et=t[e]
frac=np.array([(et[:i]==v).sum()/(et==v).sum() for i,v in enumerate(et)])
weights=gpu((t>=et[:,None]).astype(float)-frac[:,None]*((t==et[:,None])&e))
def cox(z):
 z=z.double()
 return (torch.logsumexp(z[None,:]+logw,1)-z[e]).mean()
logw=weights.log()
def pairs(group):
 t,e,b=group[3:]
 return [tuple(map(gpu,np.where(m))) for m in (e[:,None]&((t[:,None]<t)|((t[:,None]==t)&~e)),(e&b)[:,None]&(~e&b))]
pt,pv=pairs(tr),pairs(va)
def metrics(z,pp):
 out=[]
 for (a,b),tol in zip(pp,[1e-8,0]):
  delta=z.double()[a]-z.double()[b]
  out.append(float(((delta>tol).sum()+.5*(delta.abs()<=tol).sum()).double()/len(a)))
 return out
net=load_seresnet50().cuda().to(memory_format=torch.channels_last_3d).eval()
head=nn.Linear(2048,1,bias=False).cuda()
first=cfg['first']
stages=[getattr(net,'layer'+str(i)) for i in range(5)]
groups=[]
for i,stage in enumerate(stages):
 stage.requires_grad_(i>=first)
 if i>=first:groups.append(dict(params=stage.parameters(),lr=cfg['lr']*cfg['decay']**(4-i)))
groups.append(dict(params=head.parameters(),lr=cfg['head_lr']))
opt=torch.optim.AdamW(groups,weight_decay=cfg['wd'],fused=True)
batch=int(os.environ.get('COX_BATCH','64'))
a=np.load(root/'patches.npy',mmap_mode='c')
assert len(a)==len(rows)
data=torch.from_numpy(a).to('cuda',dtype=torch.bfloat16)
def forward(x,layers):
 with torch.autocast('cuda',dtype=torch.bfloat16):
  x=x.contiguous(memory_format=torch.channels_last_3d)
  for layer in layers:x=layer(x)
 return x
if first:
 with torch.no_grad():
  for j in range(0,len(data),batch):
   out=forward(data[j:j+batch],stages[:first])
   if j==0:cached=torch.empty((len(data),*out.shape[1:]),device=device,dtype=out.dtype,memory_format=torch.channels_last_3d)
   cached[j:j+batch].copy_(out)
  data=cached
def encode(ix):
 return forward(data.index_select(0,ix),stages[first:]).float().mean((2,3,4))
@torch.no_grad()
def embed(g):
 return torch.cat([encode(ix) for ix in g[1].split(batch)])
def score(f,g,training=False):
 idx=g[2]
 x=f[idx.clamp_min(0)]
 mask=(idx>=0).unsqueeze(-1)
 z=(x*mask).sum(1)/mask.sum(1) if cfg['pool']=='mean' else x.masked_fill(~mask,-torch.inf).max(1).values
 return head(nn.functional.dropout(z,cfg['dropout'],training)).flatten()
# Dropout and vertebral pooling are differentiated once outside encoder replay.
best=-1; curve=[]; tic=time.monotonic()
print('start',fold,cfg,'train',len(tr[0]),sum(e),'parameters',sum(p.numel() for p in net.parameters() if p.requires_grad))
for epoch in range(1,31):
 opt.zero_grad(set_to_none=True)
 f=embed(tr).requires_grad_()
 loss=cox(score(f,tr,True))
 loss.backward()
 err=torch.zeros((),device=device)
 for j,ix in enumerate(tr[1].split(batch)):
  h=encode(ix)
  sl=slice(j*batch,j*batch+len(ix))
  if epoch==1:err=torch.maximum(err,(h.detach()-f.detach()[sl]).abs().max())
  h.backward(f.grad[sl])
 if epoch==1:
  print('replay max error',err.item(),'gradient norms by stage',[round(float(nn.utils.clip_grad_norm_(s.parameters(),float('inf'))),5) for s in stages])
  assert err.item()<1e-4
 nn.utils.clip_grad_norm_(list(net.parameters())+list(head.parameters()),1.,error_if_nonfinite=True)
 opt.step()
 with torch.no_grad():
  z=score(embed(va),va)
  c,auc=metrics(z,pv)
  assert torch.isfinite(z).all() and torch.isfinite(loss)
  if c>best:
   chosen,best=epoch,c
   state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
   hs=head.weight.detach().cpu().clone()
 curve.append([epoch,loss.item(),c,auc])
 print(epoch,round(loss.item(),5),round(c,5),round(auc,5),round(time.monotonic()-tic,1),torch.cuda.max_memory_allocated()//2**20)
 if epoch-chosen>=5:break
net.load_state_dict(state)
with torch.no_grad():
 head.weight.copy_(hs)
 fit=score(embed(tr),tr).double()
 z=score(embed(va),va).double()
 H0=(1/(gpu((t>=et[:,None]).astype(float))@fit.exp())).sum()
 prob=-torch.expm1(-H0*z.exp())
 assert torch.isfinite(prob).all() and abs(metrics(z,pv)[0]-best)<1e-7
 np.savez(D/f'traincheck{fold}.npz',time=t,event=e,score=fit.cpu().numpy())
torch.save(dict(encoder=state,head=hs,config=cfg,epoch=chosen,fold=fold,baseline_hazard=H0.item()),D/f'fold{fold}.pt')
with (D/f'fold{fold}.csv').open('w') as stream:
 w=csv.writer(stream);w.writerow(['SubjectID','Dataset','event','time','log_hazard','risk10'])
 w.writerows(zip(va[0],[fold]*len(z),va[4].astype(int),va[3],z.tolist(),prob.tolist()))
np.savetxt(D/f'curve{fold}.csv',curve,delimiter=',',header='epoch,train_loss,outer_harrell_c,outer_binary_auc',comments='')
print('complete',fold,chosen,best)
