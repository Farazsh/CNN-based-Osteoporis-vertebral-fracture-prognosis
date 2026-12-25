from frozen_model import *
modes=['Patient','Constant10','ImageMIL','Global','NoResidual','ShuffleTrain','NoPosition','MIL_CT']
class Variant(Model):
 def __init__(self,cfg):
  super().__init__(cfg)
  self.mode=cfg['variant']
  # Match all common initial weights. For constant queries use the embedding at
  # zero standardized covariates, with smoking class 0, as initialization.
  if self.mode not in ['Patient','NoResidual','ShuffleTrain','NoPosition']:
   with torch.no_grad():
    q=torch.stack([f.bias for f in self.emb]+[self.smoke.weight[0]])
   if self.mode=='Constant10':self.fixed=nn.Parameter(q.clone())
   if self.mode in ['ImageMIL','MIL_CT']:self.fixed=nn.Parameter(q.mean(0,keepdim=True))
   del self.smoke,self.emb,self.na
  if self.mode in ['NoPosition','Global']:del self.coord
  if self.mode=='Global' and self.qg is not None:self.qg=None
  if self.mode in ['ImageMIL','MIL_CT']:self.qg=None
 def features(self,g):
  x=g.x['3']
  if self.training and self.cfg['image_dropout']:
   x=x*F.dropout(x.new_ones((len(x),1,1,x.shape[-1])),p=self.cfg['image_dropout'])
  if self.mode=='Global':x=x.mean(2)
  z=self.proj['3'](x)
  if hasattr(self,'coord'):z=z+self.coord(self.pos3)
  return self.norm['3'](z)
 def query(self,c,m):
  if hasattr(self,'fixed'):return self.fixed[None].expand(len(c),-1,-1)
  return torch.stack([f(c[:,i:i+1]) for i,f in enumerate(self.emb)]+[self.smoke(c[:,9].long())],1)+m[:,:,None]*self.na
 def forward(self,g,valid=None,source=None,z=None,return_attention=False):
  if valid is None:valid=g.valid
  c=g.c
  direct=torch.cat([c[:,:9],F.one_hot(c[:,9].long(),3).float()[:,1:]],1)
  if self.mode in ['NoResidual','MIL_CT']:direct=direct*0
  if z is None:z=self.features(g)
  if self.mode=='Global':
   ct,_=weighted(z,1,valid=valid)
  else:
   if self.training and self.mode=='ShuffleTrain':source=torch.randperm(len(c),device=c.device)
   q=self.query(c,g.m) if source is None else self.query(c[source],g.m[source])
   att,w=self.attention(q,z,valid.repeat_interleave(27,dim=1))
   ct,gate=weighted(att,1,self.qg)
  result=self.head(torch.cat([self.drop(ct),direct],1)).flatten()
  if return_attention:return result,w
  return result
