from data import *
from itertools import combinations
dev=int(sys.argv[1]);enc=sys.argv[2];mode=sys.argv[3]
root=Path('residual')/enc/'teachers'
seeds=[42,123,2026]
grid=json.loads(Path('fresh/outer0/grid.json').read_text())
choices=[0,1,3]
def window(e):return max(1,round(e*2/3)),math.ceil(e*1.5)
def train(c,j,s,E):
 tr=c.train;g=c.val
 torch.manual_seed(s)
 cfg=dict(grid[j],seed=s,variant='Image')
 net=Variant(cfg).cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
 states=[];a=[];b=[];log=[]
 for ep in range(1,window(E)[1]+1):
  net.train();opt.zero_grad();loss=tr.loss(net(tr));loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
  net.eval()
  with torch.no_grad():
   x=net(tr);z=net(g)
   log.append([ep,float(tr.loss(x)),*scores(x,tr)])
   a.append(x.cpu().numpy());b.append(z.cpu().numpy())
   states.append({k:w.cpu() for k,w in net.state_dict().items()})
 return dict(states=states,settings=cfg,stats=c.stats,log=log),np.array(a),np.array(b)
def save(p,c,ck,a,b,E):
 l,u=window(E);x=a[l-1:u].mean(0);z=b[l-1:u].mean(0)
 np.savez_compressed(p/'scores.npz',train=c.train.ids,ids=c.val.ids,fit=x,z=z)
 torch.save(dict(**ck,E=E),p/'traj.pt')
if mode=='single':
 key=str(dev);c=Cohort(key,enc)
 for j in choices:
  for s in seeds:
   p=root/key/str(j)/str(s);p.mkdir(parents=True,exist_ok=True)
   if (p/'val.json').exists():continue
   ck,a,b=train(c,j,s,20)
   vals={}
   for target in '0123'.replace(key,''):
    mask=c.fold[c.test]==int(target);sel=c.val.e[mask];bi=c.val.binary[mask]
    l,r=np.where((sel&bi)[:,None]&(~sel&bi)[None,:])
    for E in [6,10,14,20]:
     start,end=window(E);z=b[start-1:end,mask].mean(0)
     vals[target+'_'+str(E)]=float(((z[l]>z[r])+.5*(z[l]==z[r])).mean())
   save(p,c,ck,a,b,10)
   (p/'val.json').write_text(json.dumps(vals));print(key,j,s)
else:
 for key in [''.join(k) for i,k in enumerate(combinations('0123',2)) if i%4==dev]:
  c=Cohort(key,enc)
  table=[]
  for j in choices:
   for E in [6,10,14,20]:
    vals=[json.loads((root/t/str(j)/str(s)/'val.json').read_text())[key.replace(t,'')+'_'+str(E)] for t in key for s in seeds]
    table.append(dict(j=j,E=E,auc=np.mean(vals)))
  best=max(table,key=lambda x:x['auc'])
  for s in seeds:
   p=root/key/str(s);p.mkdir(parents=True,exist_ok=True)
   if (p/'traj.pt').exists():continue
   ck,a,b=train(c,best['j'],s,best['E'])
   save(p,c,ck,a,b,best['E'])
  (root/key/'grid.json').write_text(json.dumps(table));print(key,best)
