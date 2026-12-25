"""One full-cohort Efron update per epoch via embedding gradient replay."""
import os,sys,time,json,csv,hashlib
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path("../..").resolve()))
from load_seresnet50 import torch,nn,load_seresnet50,default_checkpoint
sys.path.insert(0,str(Path('../..').resolve()))
import runpy
fold_index=int(sys.argv[1])
keyfold="0123".replace(str(fold_index),"")
for seed in json.loads(Path("ten/plan.json").read_text())["seeds"]:
 D=Path("ten/Cox")/f"fold{fold_index}"/str(seed)/"encoder"
 if (D/"done.json").exists():continue
 print("seed",seed,flush=True)
 D.mkdir(exist_ok=True,parents=True)
 root=Path('../../survival_outputs/cox_encoder')
 cfg=dict(first=0,lr=1e-5,head_lr=.001,decay=.8,dropout=.4,wd=.01,pool='mean')
 fold=keyfold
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
 torch.manual_seed(seed)
 device='cuda'
 def gpu(a):return torch.as_tensor(a,device=device)
 def cohort(test):
  ids=[k for k in people if ref[k]['Dataset'] in fold]
  patches=[];indices=[]
  for k in ids:
   ps=list(people[k].values())
   indices.append([len(patches),len(patches)+1 if len(ps)==2 else -1])
   patches+=ps
  t=np.array([min(3653,float(ref[k]['TimeToFrax'])) for k in ids])
  e=np.array([bool(int(ref[k]['IF10SQ1'])) for k in ids])
  binary=np.array([ref[k]['cnn']=='True' for k in ids])
  return ids,gpu(patches),gpu(indices),t,e,binary
 tr=cohort(False)
 assert len(fold) in [2,3] and set(ref[k]['Dataset'] for k in tr[0])==set(fold)
 assert [r['Filename'] for r in rows]==[r['Filename'] for r in csv.DictReader((root.parent/'extracted_features/metadata.csv').open())]
 t,e=tr[3:5]; et=t[e]
 frac=np.array([(et[:i]==v).sum()/(et==v).sum() for i,v in enumerate(et)])
 weights=gpu((t>=et[:,None]).astype(float)-frac[:,None]*((t==et[:,None])&e))
 def cox(z):
  z=z.double()
  return (torch.logsumexp(z[None,:]+logw,1)-z[e]).mean()
 logw=weights.log()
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
 for epoch in range(1,11):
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

  print(epoch,loss.item(),round(time.monotonic()-tic,2))
  curve.append([epoch,loss.item()])
 torch.save(dict(encoder=net.state_dict(),head=head.state_dict(),cfg=cfg,epochs=epoch,folds=fold),D/'encoder.pt')
 tokens=np.empty((len(rows),27,1024),dtype=np.float16)
 with torch.no_grad():
  for i in range(0,len(data),batch):
   x=forward(data[i:i+batch],stages[:4])
   tokens[i:i+batch]=x.flatten(2).transpose(1,2).half().cpu().numpy()
 assert np.isfinite(tokens).all()
 np.save(D/'tokens.npy',tokens)
 (D/'done.json').write_text(json.dumps(dict(seed=seed,cfg=cfg,folds=fold,train=len(tr[0]),events=int(sum(e)),curve=curve)))
