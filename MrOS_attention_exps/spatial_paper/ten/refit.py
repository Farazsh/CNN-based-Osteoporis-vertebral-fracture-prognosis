from data import *
from branch import Adapt
import random,time
f=int(sys.argv[1])
key='0123'.replace(str(f),'')
plan=json.loads(Path('ten/plan.json').read_text())
def window(e):return max(1,round(e*2/3)),math.ceil(e*1.5)
def train(c,j,s,E):
 tr=c.train;g=c.val
 torch.manual_seed(s)
 cfg=dict(cfg0,seed=s,variant='Image')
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
def run(enc,s,p,c):
 global cfg0
 hp=plan[enc][f];cfg0=hp['settings']
 E=hp['E'];L=hp['center'];j=hp['adapt_trial']
 tr,g=c.train,c.val
 for h in [tr,g]:
  for field in ('cached','refmap','anchor'):
   if hasattr(h,field):delattr(h,field)
  h.X=torch.cat([h.c[:,:9],F.one_hot(h.c[:,9].long(),3).float()[:,1:]],1)
 random.seed(s);np.random.seed(s)
 assert not set(tr.ids)&set(g.ids) and len(tr.ids)+len(g.ids)==3654
 assert g.e.sum()==[22,23,23,24][f]
 ck,a,b=train(c,hp['image_trial'],s,E)
 l,u=window(E);tr.base=gpu(a[l-1:u].mean(0));g.base=gpu(b[l-1:u].mean(0))
 torch.save(dict(**ck,E=E),p/'Image.pt')
 net=Variant(ck['settings']).cuda().eval();net.load_state_dict(ck['states'][E-1])
 rows=[]
 for name in plan['models']:
  if name=='Image':
   fit=tr.base;z=g.base;center=E
   hist=ck['log'];pred=b[l-1:u]
  else:
   center=L
   torch.manual_seed(s)
   m=Adapt(net,name,j).cuda()
   opt=m.optimizer()
   fits=[];preds=[];hist=[];states=[]
   start,end=window(L)
   m.eval()
   with torch.no_grad():
    assert (m(tr)[0]-tr.base).abs().max()<1e-5
   for ep in range(1,end+1):
    m.train();opt.zero_grad()
    v,reg,_=m(tr,True);loss=tr.loss(v)
    if reg is not None:loss=loss+reg
    loss.backward();nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True);opt.step()
    m.eval()
    with torch.no_grad():
     t=m(tr)[0];hist.append([ep,float(tr.loss(t)),*scores(t,tr)])
     if ep>=start:
      fits.append(t);preds.append(m(g)[0])
     states.append({k:w.detach().cpu().clone() for k,w in m.state_dict().items() if not k.startswith('ref.')})
   fit=torch.stack(fits).mean(0);pred=torch.stack(preds);z=pred.mean(0);pred=pred.cpu().numpy()
   torch.save(dict(states=states,center=L,profile=j,name=name,seed=s),p/f'{name}.pt')
  np.savetxt(p/f'{name}.csv',hist,delimiter=',',header='epoch,train_loss,train_auc,train_c',comments='')
  np.savez_compressed(p/f'{name}.npz',ids=g.ids,e=g.e,t=g.t,cnn=g.binary,z=z.cpu().numpy(),window=pred,fit=fit.cpu().numpy(),times=tr.t,events=tr.e,train_ids=tr.ids,train_cnn=tr.binary)
  ta,tc=scores(fit,tr);va,vc=scores(z,g)
  rows.append(dict(encoder=enc,fold=f,seed=s,model=name,center=center,start=window(center)[0],end=window(center)[1],train_auc=ta,train_c=tc,outer_auc=va,outer_c=vc))
 (p/'done.json').write_text(json.dumps(rows,indent=2))
 print(enc,f,s,'complete',flush=True)
for enc in ['Frozen','Cox']:
 c=None
 for s in plan['seeds']:
  p=Path('ten')/enc/f'fold{f}'/str(s);p.mkdir(exist_ok=True,parents=True)
  if (p/'done.json').exists():continue
  if enc=='Cox':
   while not (p/'encoder/done.json').exists():time.sleep(3)
   assert json.loads((p/'encoder/done.json').read_text())['seed']==s
  if c is None or enc=='Cox':c=Cohort(key,enc,p)
  run(enc,s,p,c)
