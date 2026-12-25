from nested_data import *
fold=int(sys.argv[1])
root=Path('nested_ft')/f'outer{fold}'
root.mkdir(parents=True,exist_ok=True)
rng=np.random.default_rng(41127)
def levels(xs):return rng.permutation(xs).tolist()
configs=[]
for d,h,lr,wd,drop,im,norm,vd in zip(levels([8,16,16,32]*3),levels([1,2]*6),levels(np.geomspace(.0004,.004,12)),levels(np.geomspace(.0003,.1,12)),levels(np.linspace(.1,.45,12)),levels([0,.05,.15,.25]*3),levels([False,False,True]*4),levels([0,0,.1]*4)):
 configs.append(dict(dim=d,heads=h,lr=lr,wd=wd,dropout=drop,image_dropout=im,norm=norm,vdrop=vd,arch=6,weighted=True,setting=0,reg=0))
(root/'grid.json').write_text(json.dumps(configs,indent=2))
seeds=[42,123,2026]
models=['Image','Free']
vs=[i for i in range(4) if i!=fold]
sets={i:Cohort(fold,'NestedCox',inner=i) for i in vs+[None]}
outer=sets[None]
for v in vs:
 c=sets[v]
 assert set(c.train.ids).isdisjoint(c.val.ids) and set(c.train.ids)|set(c.val.ids)==set(outer.train.ids)
assert set(outer.train.ids).isdisjoint(outer.val.ids)
def fit(name,j,s,v,E=None):
 c=sets[v];tr,g=c.train,c.val
 p=root/name/f'c{j:02}'/str(s)/('refit' if v is None else f'inner{v}')
 p.mkdir(parents=True,exist_ok=True)
 dest=p/'result.json'
 if dest.exists():return json.loads(dest.read_text())
 cfg=dict(configs[j],variant=name,seed=s)
 torch.manual_seed(s)
 net=Variant(cfg).cuda()
 opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
 states=[];preds=[];rows=[];best=-1
 for ep in range(1,101 if E is None else math.ceil(1.5*E)+1):
  net.train();opt.zero_grad();loss=tr.loss(net(tr));loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
  net.eval()
  with torch.no_grad():
   a=net(tr);row=[ep,float(tr.loss(a)),*scores(a,tr)]
   if E is None:
    z=net(g);row.extend([float(g.loss(z)),*scores(z,g)])
    if row[5]>best:best=row[5];peak=ep
   elif ep>=max(1,round(2*E/3)):preds.append(net(g).cpu().numpy())
   rows.append(row)
   states.append({k:w.cpu() for k,w in net.state_dict().items()})
  if E is None and ep-peak>=12:break
 with (p/'epochs.csv').open('w') as stream:
  w=csv.writer(stream);w.writerow(['epoch','train_loss','train_auc','train_c']+(['val_loss','val_auc','val_c'] if E is None else []));w.writerows(rows)
 torch.save(dict(states=states,settings=cfg,stats=c.stats),p/'trajectory.pt')
 r=dict(model=name,fold=fold,seed=s,trial=j,inner=v,epochs=ep,train_n=len(tr.ids),eval_n=len(g.ids),path=str(p))
 if E is None:r.update(peak=peak,auc=best,C=rows[peak-1][6])
 else:
  z=np.mean(preds,0);auc,ci=scores(gpu(z),g)
  r.update(E=E,start=ep-len(preds)+1,auc=auc,C=ci)
  np.savez_compressed(p/'scores.npz',ids=g.ids,e=g.e,t=g.t,cnn=g.binary,z=z,window=preds)
 dest.write_text(json.dumps(r))
 return r
table=[]
for j in range(len(configs)):
 for name in models:
  runs=[fit(name,j,s,v) for s in seeds for v in vs]
  table.append(dict(model=name,trial=j,auc=float(np.mean([r['auc'] for r in runs])),duration={str(s):int(np.median([r['peak'] for r in runs if r['seed']==s])) for s in seeds}))
  print(fold,name,j,table[-1]['auc'])
winners={name:max((r for r in table if r['model']==name),key=lambda r:r['auc']) for name in models}
(root/'locked.json').write_text(json.dumps(dict(table=table,winners=winners),indent=2))
for name,r in winners.items():
 for s in seeds:print(fit(name,r['trial'],s,None,r['duration'][str(s)]))
