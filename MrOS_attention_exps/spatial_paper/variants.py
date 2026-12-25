from model import *
class Variant(Model):
 def __init__(self,cfg):
  super().__init__(cfg)
  self.mode=cfg['variant'];self.penalty=0
  if self.mode=='Joint':self.joint=nn.Linear(11,10*self.d)
  if self.mode in ['FiLM','Gated']:self.mod=nn.Linear(11,self.d*(2 if self.mode=='FiLM' else 1))
  if self.mode=='NoPosition':self.coord.weight.data.zero_();self.coord.requires_grad_(False)
 def forward(self,g,valid=None,source=None,z=None,info=False):
  c=g.c;valid=g.valid if valid is None else valid
  if self.training and self.cfg['vdrop']:
   rem=valid.all(1)&(torch.rand(len(c),device=c.device)<self.cfg['vdrop'])
   valid=valid&~(rem[:,None]&F.one_hot(torch.randint(2,(len(c),),device=c.device),2).bool())
  direct=torch.cat([c[:,:9],F.one_hot(c[:,9].long(),3).float()[:,1:]],1)
  if z is None:z=torch.cat(list(self.project(g).values()),2)
  if self.mode=="Pooled":z=z.mean(2,keepdim=True)
  mask=valid.repeat_interleave(z.shape[2],1)
  def query(x,m):
   return torch.stack([f(x[:,i:i+1]) for i,f in enumerate(self.emb)]+[self.smoke(x[:,9].long())],1)+m[:,:,None]*self.na
  q=query(c,g.m);q0=query(c*0,g.m*0)
  mode=self.mode.replace('Two','')
  if mode=='Joint':q=self.joint(direct).view(len(c),10,-1);q0=self.joint(direct*0).view_as(q)
  if mode=='Shuffle' and self.training:source=torch.randperm(len(c),device=c.device)
  if source is not None:q=q[source]
  def pool(q,x):
   att,w=self.attention(q,x,mask)
   ct,gate=weighted(att,1,self.qg)
   return ct,w,gate
  if mode in ['Constant','MIL','Image','Gated','FiLM']:q=q0
  if mode in ['MIL','Image','Gated','FiLM']:q=q.mean(1,keepdim=True)
  ct,w,gate=pool(q,z)
  if mode=='Global':ct=weighted(z.mean(2),1,valid=valid)[0]
  if mode=='Gated':ct=ct*self.mod(direct).sigmoid()
  if mode=='FiLM':
   a,b=self.mod(direct).chunk(2,1);ct=ct*(1+a)+b
  if mode in ['Image','NoDirect']:direct=direct*0
  if mode not in ['Standard','Global','MIL','Image','Gated','FiLM','Constant']:
   ref=pool(q0,z)[0]
   zero=self.coord(torch.cat([getattr(self,'pos'+k) for k in self.levels],1))[None]
   if mode=="Pooled":zero=zero.mean(2,keepdim=True)
   zero=zero.expand_as(z)
   delta=ct-ref-(pool(q,zero)[0]-pool(q0,zero)[0])
   self.penalty=self.cfg['reg']*F.linear(delta,self.head.weight[:,:self.d]).square().mean()
   ct=ref+delta
  out=self.head(torch.cat([self.drop(ct),direct],1)).flatten()
  return (out,w.mean(1),gate) if info else out
