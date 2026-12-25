from data import *
class Clinical(nn.Module):
 def __init__(self,name,j):
  super().__init__();self.name=name;self.j=j
  self.linear=name in ['R0','A1','A2']
  if self.linear:self.cl=nn.Linear(11,1,bias=False)
  else:
   n=[4,8,16][j]
   self.cl=nn.Sequential(nn.Linear(11,n),nn.Tanh(),nn.Dropout([.1,.3,.45][j]),nn.Linear(n,1,bias=False))
  nn.init.zeros_((self.cl if self.linear else self.cl[-1]).weight)
  if name=='A5':self.gate=nn.Linear(12,1)
 def forward(self,h,train_offset=False,perm=None):
  x=h.X if perm is None else h.X[perm]
  z=h.offset if train_offset else h.base
  y=self.cl(x).flatten()
  if self.name=='A4':y=[.25,.5,1.][self.j]*y.tanh()
  if self.name=='A5':y=y*self.gate(torch.cat([x,z[:,None]],1)).flatten().sigmoid()
  return (y if self.name=='R0' else z+y),None,None
