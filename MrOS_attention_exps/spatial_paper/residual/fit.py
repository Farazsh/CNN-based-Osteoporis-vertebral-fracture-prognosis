from data import *
from clinical import Clinical
f=int(sys.argv[1]);enc=sys.argv[2];phase=sys.argv[3];names=sys.argv[4:]
seeds=[42,123,2026]
root=Path('residual')/enc;teacher=root/'teachers'
src=Path('fresh' if enc=='Frozen' else 'nested_ft')/f'outer{f}'
outer='0123'.replace(str(f),'')
def read(p):return json.loads(p.read_text())
def store(p,r):p.write_text(json.dumps(r,indent=1))
def subset(g,mask):
 h=copy.copy(g)
 for k in ['ids','t','e','binary','c','m','valid','event']:setattr(h,k,getattr(g,k)[mask])
 h.x={'3':g.x['3'][mask]};h.comp=pairs(h.t,h.e,h.binary)
 h.logw=g.logw[mask[g.e]][:,mask]
 return h
def features(g):
 return torch.cat([g.c[:,:9],F.one_hot(g.c[:,9].long(),3).float()[:,1:]],1)
def attach(c,key,s):
 tr,g=c.train,c.val
 if len(key)==3:
  p=next(src.glob(f'Image/*/{s}/refit'))
  ck=torch.load(p/'trajectory.pt',map_location='cpu',weights_only=False)
  E=read(p/'result.json')['E']
 else:
  p=teacher/key/str(s);ck=torch.load(p/'traj.pt',map_location='cpu',weights_only=False);E=ck['E']
 net=Variant(ck['settings']).cuda().eval()
 with torch.no_grad():
  for h in [tr,g]:
   h.X=features(h)
   zs=[]
   for st in ck['states'][max(1,round(E*2/3))-1:math.ceil(1.5*E)]:
    net.load_state_dict(st);zs.append(net(h))
   h.base=torch.stack(zs).mean(0)
  net.load_state_dict(ck['states'][E-1])
  arr=np.load(p/'scores.npz')
  ref=dict(zip(arr['ids'],arr['z']))
  np.testing.assert_allclose(g.base.cpu(),[ref[i] for i in g.ids],atol=2e-5)
  offsets={}
  for k in key:
   sub=key.replace(k,'');q=teacher/sub
   if len(sub)==1:q=q/'0'
   with np.load(q/str(s)/'scores.npz') as z:
    assert not set(z['train'])&set(z['ids'])
    for i,x in zip(z['ids'],(z['z']-z['fit'].mean())/z['fit'].std()):
     if i in offsets:continue
     offsets[i]=x
  tr.offset=gpu(np.array([offsets[i] for i in tr.ids]))*tr.base.std()+tr.base.mean()
  g.offset=g.base
 return net,str(p),E
def window(e):return max(1,round(2*e/3)),math.ceil(1.5*e)
def fit(c,key,net,source,E,s,name,j,centers,p,final):
 tr,g=c.train,c.val
 p.mkdir(parents=True,exist_ok=True)
 if (p/'done.json').exists():return read(p/'done.json')
 torch.manual_seed(s)
 if name.startswith('A') or name=='R0':
  m=Clinical(name,j).cuda()
  linear=m.linear
  if linear:
   lam=[.05,.5,5.][j]
   lr=.32/(1+lam)
   opt=torch.optim.SGD(m.parameters(),lr=lr)
  else:opt=torch.optim.AdamW(m.parameters(),lr=[.003,.01,.003][j],weight_decay=.05)
 else:
  from branch import Adapt
  m=Adapt(net,name,j).cuda();opt=m.optimizer();linear=False
 hist=[];states=[];fits=[];pred=[];extras=[];curves=[]
 start,end=window(max(centers))
 for ep in range(1,end+1):
  m.train();opt.zero_grad()
  z,reg,_=m(tr,True)
  loss=tr.loss(z)
  if linear:loss=loss+lam*(.25 if name=='A2' else .5)*m.cl.weight.square().sum()
  if reg is not None:loss=loss+reg
  loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
  if name=='A2':
   with torch.no_grad():m.cl.weight.copy_(F.softshrink(m.cl.weight,lambd=lr*.5*lam))
  m.eval()
  with torch.no_grad():
   a,_,_=m(tr);fits.append(a)
   row=[ep,float(loss),float(tr.loss(a)),*scores(a,tr)]
   if not final or ep>=start:
    b,_,maps=m(g);pred.append(b)
    if not final:row.extend([float(g.loss(b)),*scores(b,g)])
    elif maps is not None:extras.append(maps)
   hist.append(row)
   states.append({k:w.detach().cpu().clone() for k,w in m.state_dict().items() if not k.startswith('ref.')})
 with (p/'epochs.csv').open('w') as stream:
  w=csv.writer(stream);w.writerow(['epoch','objective','train_loss','train_auc','train_c']+([] if final else ['val_loss','val_auc','val_c']));w.writerows(hist)
 torch.save(dict(states=states,source=source,E=E,name=name,j=j,stats=c.stats),p/'traj.pt')
 for L in centers:
  l,u=window(L);a=torch.stack(fits[l-1:u]).mean(0);b=torch.stack(pred if final else pred[l-1:u]).mean(0)
  ta,tc=scores(a,tr);va,vc=scores(b,g)
  curves.append(dict(name=name,enc=enc,outer=f,train=key,seed=s,trial=j,center=L,start=l,end=u,train_auc=ta,train_c=tc,auc=va,C=vc,path=str(p)))
 if final:
  info=dict(ids=g.ids,t=g.t,e=g.e,cnn=g.binary,z=b.cpu().numpy(),fit=a.cpu().numpy(),train_ids=tr.ids,times=tr.t,events=tr.e,base=g.base.cpu().numpy(),basefit=tr.base.cpu().numpy(),X=g.X.cpu().numpy(),valid=g.valid.cpu().numpy())
  if extras:
   info['maps']=torch.stack(extras).mean(0).cpu().numpy()
  np.savez_compressed(p/'scores.npz',**info)
 store(p/'done.json',curves)
 return curves
def directory(name):return root/phase/name/f'outer{f}'
def grid(name):
 if name.startswith('C') and name!='Continue':
  return [read(root/'P3'/'B4'/f'outer{f}'/'locked.json')['trial']]
 return range(3)
def centers(name):return [1,2,3,4] if name=='Bshort' else [6,12,18,24] if name=='R3x' else [3,6,9,12] if name not in ['R0','A1','A2'] else [2,4,8,16]
for target in [*outer,None]:
 key=outer.replace(target,'') if target else outer
 c=Cohort(key,enc)
 if target:c.val=subset(c.val,c.fold[c.test]==int(target))
 assert set(c.train.ids).isdisjoint(c.val.ids)
 for s in seeds:
  for h in [c.train,c.val]:
   for field in ["anchor","cached","refmap"]:
    if hasattr(h,field):delattr(h,field)
  net,source,E=attach(c,key,s)
  for name in names:
   d=directory(name)
   if target:
    for j in grid(name):fit(c,key,net,source,E,s,name,j,centers(name),d/f'inner{target}'/str(s)/str(j),False)
   else:
    win=read(d/'locked.json')
    print(fit(c,key,net,source,E,s,name,win['trial'],[win['center']],d/'outer'/str(s),True))
 del c
 print('finished',key)
 if target==outer[-1]:
  for name in names:
   d=directory(name);rows=[r for p in d.glob('inner*/*/*/done.json') for r in read(p)]
   table=[]
   for j in grid(name):
    for L in centers(name):
     selected=[r for r in rows if r['trial']==j and r['center']==L]
     assert len(selected)==9
     table.append(dict(trial=j,center=L,auc=np.mean([r['auc'] for r in selected])))
   store(d/'search.json',table)
   winner=max(table,key=lambda r:r['auc'])
   if name.startswith('C') and name!='Continue':winner=read(root/'P3'/'B4'/f'outer{f}'/'locked.json')
   store(d/'locked.json',winner);print(name,winner)
