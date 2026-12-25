"""Cox full10 conditioning ablations. Participant-level, one model per development fold."""
import sys,json,csv,os,math,time,copy
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
base=Path('../../survival_outputs')
fields='GIAGE1 HWBMI XMMAXSQ FFHIP_EVER FFWST_EVER MHDIAB CARDIAC_ANY MUMEDOST TUDRPRWK TURSMOKE'.split()
labels=['Age','BMI','Vertebral SQ grade','Hip fracture','Wrist or forearm fracture','Diabetes','Cardiac disease','Osteoporosis medication','Weekly alcohol','Smoking']
def gpu(x):return torch.as_tensor(x,device='cuda')
def pairs(t,e,b):
 # Comparable pairs include tied event/censor times. AUROC uses only binary cohort.
 return [tuple(gpu(v) for v in np.where(m)) for m in ((e&b)[:,None]&(~e&b)[None,:],e[:,None]&((t[:,None]<t)|((t[:,None]==t)&~e)))]
def ranking(z,comp):
 z=z.double()
 return torch.stack([((v>tol).double()+.5*(v.abs()<=tol)).mean() for v,tol in zip([z[l]-z[r] for l,r in comp],[0,1e-8])])
class Group:
 def __init__(self,ix,cohort):
  self.ids=cohort.ids[ix];self.t=t=cohort.time[ix];self.e=e=cohort.event[ix];self.binary=b=cohort.binary[ix]
  self.comp=pairs(t,e,b)
  self.event=gpu(e)
  et=t[e]
  frac=np.array([(et[:i]==v).sum()/(et==v).sum() for i,v in enumerate(et)])
  self.risk=gpu((t>=et[:,None]).astype(float))
  self.logw=(self.risk-gpu(frac[:,None]*((t==et[:,None])&e))).log()
  self.c=gpu(cohort.clin[ix]).float()
  self.m=gpu(cohort.missing[ix]).float()
  self.valid=gpu(cohort.index[ix]>=0)
  assert self.valid.any(1).all()
  self.x={}
 def loss(self,z):
  return (torch.logsumexp(self.logw+z.double()[None,:],1)-z[self.event].double()).mean()
class Cohort:
 def __init__(self,fold,enc,l2=False,inner=None):
  B=base/'extracted_features'
  src=Path(json.loads((B/'extraction_config.json').read_text())['labels'])
  src=src.with_name(src.stem+'_baseline_extended.csv')
  rows=list(csv.DictReader(src.open(),delimiter=';'))
  meta=list(csv.DictReader((B/'metadata.csv').open()))
  assert len(rows)==len(meta)==7155
  people={}
  for j,(r,m) in enumerate(zip(rows,meta)):
   assert all(r[k]==m[k] for k in ['Filename','SubjectID','Vertebra'])
   if float(r['TimeToFrax'])<=0:continue
   prev,pair=people.setdefault(r['SubjectID'],(r,[-1,-1]))
   assert all(prev[k]==r[k] for k in fields+['Dataset','TimeToFrax','IF10SQ1'])
   l=['L1','L2'].index(r['Vertebra']);assert pair[l]==-1;pair[l]=j
  data,index=zip(*people.values())
  self.index=np.array(index);self.ids=np.array(list(people))
  def col(k):return np.array([float(r[k] or 'nan') for r in data])
  tr=col('Dataset')!=fold
  self.time=np.minimum(col('TimeToFrax'),3653)
  self.event=col('IF10SQ1')==1
  ref={r['SubjectID']:r for r in csv.DictReader((base/'figures_en/oof.csv').open())}
  self.binary=np.array([ref[k]['cnn']=='True' for k in people])
  assert all(float(r[k])==float(ref[r['SubjectID']][k]) for r in data for k in ['Dataset','IF10SQ1','TimeToFrax'])
  assert len(data)==3654 and self.binary.sum()==2549 and self.event.sum()==92 and self.event[~tr].sum()==[22,23,23,24][fold]
  assert ((self.index>=0).all(1)).sum()==3499
  va=~tr
  if inner is not None:
   assert enc=="Frozen" and inner!=fold
   va=col("Dataset")==inner;tr=tr&~va
  raw=np.stack([col(k) for k in fields],1)
  self.missing=np.isnan(raw)
  imp=np.array([np.nanmedian(a) if k in ['GIAGE1','HWBMI','TUDRPRWK'] else np.bincount(a[np.isfinite(a)].astype(int)).argmax() for k,a in zip(fields,raw[tr].T)])
  raw=np.where(self.missing,imp,raw);raw[:,8]=np.log1p(raw[:,8])
  mu,sd=raw[tr,:9].mean(0),raw[tr,:9].std(0)
  raw[:,:9]=(raw[:,:9]-mu)/sd
  self.raw=raw[:,:3]*sd[:3]+mu[:3];self.test=va;self.clin=raw
  self.stats=dict(fields=fields,impute=imp.tolist(),mean=mu.tolist(),std=sd.tolist())
  self.train=Group(tr,self);self.val=Group(va,self)
  import hashlib
  loc=base/'attention_cox_hpo'/f'cache{fold}'
  receipt=json.loads((loc/'verified.json').read_text())
  assert receipt['fold']==fold and receipt['max_error']<1e-4
  ck=base/'cox_encoder/full10'/f'fold{fold}.pt'
  assert hashlib.sha256(ck.read_bytes()).hexdigest()==receipt['sha256']
  for layer,n,c in ([(2,216,512)] if l2 else [])+[(3,27,1024)]:
   folder=f'attention_cox_hpo/cache{fold}/layer{layer}' if enc=='Cox' else ('attention_pilot' if layer==2 else 'attention_hpo')
   arr=np.concatenate([np.load(base/folder/f'part{i}.npy') for i in range(4)])
   assert arr.shape==(7155,n,c) and np.isfinite(arr).all()
   for g,idx in [(self.train,tr),(self.val,va)]:
    x=gpu(arr[self.index[idx].clip(min=0)]).float()
    if g is self.train:
     mask=g.valid[:,:,None,None];count=mask.sum()*n
     mu=(x*mask).sum((0,1,2))/count
     sd=(((x-mu).square()*mask).sum((0,1,2))/count).sqrt().clamp_min(1e-5)
     self.stats[str(layer)]=[mu.cpu(),sd.cpu()]
    g.x[str(layer)]=x.sub_(mu).div_(sd).clamp_(-6,6).masked_fill_(~g.valid[:,:,None,None],0)
    del x
   del arr
  torch.cuda.empty_cache()
def weighted(x,dim,gate=None,valid=None):
 shape=x.shape[:-1]
 scores=gate(x).squeeze(-1) if gate is not None else x.new_zeros(shape)
 if valid is not None:scores=scores.masked_fill(~valid,-torch.inf)
 w=scores.softmax(dim)
 return (w.unsqueeze(-1)*x).sum(dim),w
class Model(nn.Module):
 def __init__(self,cfg):
  super().__init__()
  self.cfg=cfg; a=self.a=cfg['arch'];d=self.d=cfg['dim'];self.h=cfg['heads']
  self.levels=[] if a==1 else ['2'] if a==5 else ['3'] if a==6 else ['2','3']
  self.drop=nn.Dropout(cfg['dropout'])
  if cfg["setting"]==12:self.head=nn.Linear(d+11,1,bias=False)
  self.proj=nn.ModuleDict();self.norm=nn.ModuleDict()
  for k in self.levels:
   self.proj[k]=nn.Linear(512 if k=='2' else 1024,d,bias=False)
   self.norm[k]=nn.LayerNorm(d) if cfg['norm'] else nn.Identity()
   n=6 if k=='2' else 3
   self.register_buffer('pos'+k,torch.cartesian_prod(torch.tensor([-1.,1.]),*[torch.linspace(-1,1,n)]*3).reshape(2,-1,4))
  if a>=4:self.coord=nn.Linear(4,d,bias=False)
  if a==4:self.mil=nn.Parameter(torch.randn(1,1,d)*.2)
  if a>=5:
   self.emb=nn.ModuleList(nn.Linear(1,d) for _ in range(9))
   self.smoke=nn.Embedding(3,d);self.na=nn.Parameter(torch.zeros(10,d))
  if cfg["setting"]!=12:self.head=nn.Linear(d+11,1,bias=False)
  def gate(test):return nn.Linear(d,1,bias=False) if test else None
  self.sg=gate(a in [8,10,11]);self.vg=gate(a>=9);self.qg=gate(a>=5 and cfg['weighted'])
 def project(self,g):
  images={}
  for k in self.levels:
   x=g.x[k]
   if self.a<4:x=x.mean(2)
   if self.training and self.cfg['image_dropout']:
    x=x*F.dropout(x.new_ones((len(x),)+((1,)*(x.ndim-2))+(x.shape[-1],)),p=self.cfg['image_dropout'])
   z=self.proj[k](x)
   if self.a>=4:z=z+self.coord(getattr(self,'pos'+k))
   images[k]=self.norm[k](z)
  return images
 def attention(self,q,z,mask=None):
  # Multihead scaled dot product, shared value/key projection.
  b,t,d=q.shape;h=self.h
  q=q.reshape(b,t,h,d//h).transpose(1,2)
  z=z.reshape(b,-1,h,d//h).transpose(1,2)
  logits=q@z.transpose(-1,-2)/math.sqrt(d//h)
  if mask is not None:logits=logits.masked_fill(~mask[:,None,None,:],-torch.inf)
  w=logits.softmax(-1)
  return (w@z).transpose(1,2).reshape(b,t,d),w
 def forward(self,g,valid=None,clinical=None,images=None,inspect=False):
  a=self.a
  c,m=(g.c,g.m) if clinical is None else clinical
  b=len(c)
  valid=g.valid if valid is None else valid
  direct=torch.cat([c[:,:9],F.one_hot(c[:,9].long(),3)[:,1:].float()],1)
  if a==1:return self.head(direct).flatten()
  if self.training and self.cfg['vdrop']>0:
   remove=valid.all(1)&(torch.rand(b,device=c.device)<self.cfg['vdrop'])
   valid=valid&~(remove[:,None]&F.one_hot(torch.randint(2,(b,),device=c.device),2).bool())
  if images is None:images=self.project(g)
  info={}
  if a<=3:
   level=torch.stack(list(images.values()),2).mean(2)
   ct,_=weighted(level,1,valid=valid)
  else:
   if a==4:q=self.mil.expand(b,-1,-1)
   else:q=torch.stack([f(c[:,i:i+1]) for i,f in enumerate(self.emb)]+[self.smoke(c[:,9].long())],1)+m[:,:,None]*self.na
   if a<8:
    z=torch.cat(list(images.values()),2)
    att,_=self.attention(q,z,valid.repeat_interleave(z.shape[2],dim=1))
   else:
    # Each vertebra is isolated until masked pooling. Invalid local outputs are zeroed.
    qq=q[:,None].expand(-1,2,-1,-1).reshape(2*b,10,self.d)
    pieces=[]
    for k,z in images.items():
     local,w=self.attention(qq,z.reshape(2*b,-1,self.d))
     pieces.append(local.view(b,2,10,self.d)*valid[:,:,None,None])
     if inspect:info['spatial'+k]=w.view(b,2,self.h,10,-1).mean(2)*valid[:,:,None,None]
    level,sw=weighted(torch.stack(pieces,3),3,self.sg)
    att,vw=weighted(level,1,self.vg,valid[:,:,None])
    if inspect:info.update(scale=sw*valid[:,:,None,None],vertebra=vw)
   ct,qw=weighted(att,1,self.qg)
   if inspect:info['query']=qw
  x=self.drop(ct)
  z=self.head(x if a==2 else torch.cat([x,direct],1)).flatten()
  return (z,info) if inspect else z
