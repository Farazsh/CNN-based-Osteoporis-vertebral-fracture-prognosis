from data import *
class Adapt(nn.Module):
 def __init__(self,teacher,name,j):
  super().__init__()
  self.name=name;self.j=j
  self.ref=copy.deepcopy(teacher).requires_grad_(False)
  self.net=copy.deepcopy(teacher)
  self.mode='B4' if name.startswith('C') and name!='Continue' else name.rstrip('q')
  self.fixed=self.mode in ['B1','B2','D']
  self.net.requires_grad_(not self.fixed)
  if self.mode=='B3':
   self.net.proj.requires_grad_(False);self.net.coord.requires_grad_(False)
  d=self.net.d
  self.direct=nn.Linear(11,1,bias=False);nn.init.zeros_(self.direct.weight)
  self.emb=nn.ModuleList([nn.Linear(1,4) for _ in range(9)]+[nn.Embedding(3,4)])
  self.na=nn.Parameter(torch.zeros(10,4))
  self.delta=nn.Linear(40,d,bias=False);nn.init.zeros_(self.delta.weight)
  self.extra=nn.Linear(d,1,bias=False);nn.init.zeros_(self.extra.weight)
  if name in ['R3','R3x']:self.net=Variant(dict(teacher.cfg,variant='MIL')).cuda()
 def optimizer(self):
  j=self.j
  groups=[dict(params=self.net.parameters(),lr=self.net.cfg['lr']*([.5,1.,1.5][j] if self.name=='R3x' else 1.) if self.name in ['R3','R3x'] else [1e-5,1e-4,3e-4][j]),dict(params=[v for k,v in self.named_parameters() if not k.startswith(('net.','ref.'))],lr=[.001,.003,.01][j])]
  return torch.optim.AdamW(groups,weight_decay=.05)
 def project(self,h):
  n=self.net
  z=n.project(h)['3']
  # baseline image query is the mean of ten learned zero-input embeddings
  q=torch.stack([f.bias for f in n.emb]+[n.smoke.weight[0]]).mean(0)[None,None,:].expand(len(h.c),1,-1)
  mask=h.valid.repeat_interleave(z.shape[2],1)
  x,w=n.attention(q,z,mask)
  return q,z,mask,x[:,0],w.mean(1)[:,0]
 def forward(self,h,train_offset=False,perm=None):
  name=self.name;mode=self.mode;n=self.net
  if name in ['R3','R3x']:return n(h),None,None
  n.eval();self.ref.eval()
  if self.fixed and hasattr(h,'cached'):q,z,mask,x,w=h.cached
  else:
   q,z,mask,x,w=self.project(h)
   if self.fixed:h.cached=(q,z,mask,x,w)
  head=n.head.weight[:,:n.d]
  uncond=F.linear(x,head).flatten()
  if not hasattr(h,'anchor'):
   with torch.no_grad():h.anchor=self.ref(h)
  base=h.base+uncond-h.anchor
  if mode=='Continue' or name=='C0':return base,None,w
  if mode=='D':return base+self.direct(h.X).flatten(),None,w
  c,m,X=(h.c,h.m,h.X) if perm is None else (h.c[perm],h.m[perm],h.X[perm])
  vec=torch.stack([l(c[:,i:i+1]) for i,l in enumerate(self.emb[:9])]+[self.emb[9](c[:,9].long())],1)+m[:,:,None]*self.na
  vec=vec.tanh()
  active=torch.ones_like(base)
  if self.training and name in ['C4','C6','C7','C7d','C7q']:active=(torch.rand_like(base)>(.25 if name=='C4' else .5)).float()
  if self.training and name=='C5':
   keep=(torch.rand_like(c)>.2).float();vec=vec*keep[:,:,None];X=X*torch.cat([keep,keep[:,9:]],1)
  dq=self.delta(vec.flatten(1))[:,None]*active[:,None,None]
  if name=='C7d':dq=dq*0
  y,v=n.attention(q+dq,z,mask);v=v.mean(1)[:,0]
  dx=y[:,0]-x
  out=base+F.linear(dx,head).flatten()
  if mode!='B1':out=out+self.extra(dx).flatten()
  if not name.endswith('q'):out=out+active*self.direct(h.X if getattr(self,"hold",False) else X).flatten()
  reg=0.
  if self.training:
   if name=='C1':reg=reg+.5*h.loss(base)
   if name in ['B5','C2']:
    drift=base-h.base;reg=reg+(drift-drift.mean()).square().mean()
   if name in ['C3','C6']:
    with torch.no_grad():
     if not hasattr(h,'refmap'):h.refmap=self.ref(h,info=True)[1][:,0]
    reg=reg+js(v,h.refmap).mean()
  return out,reg,v
