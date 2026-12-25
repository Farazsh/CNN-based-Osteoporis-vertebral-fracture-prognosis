from spatial import *
fold=int(sys.argv[1])
root=Path('internal')/f'outer{fold}'
for v in [k for k in range(4) if k!=fold]+[None]:
 data=Cohort(fold,'Frozen',inner=v)
 tr,va=data.train,data.val
 assert not set(tr.ids)&set(va.ids)
 for p in sorted(root.glob('*_*')):
  src=p/(f'inner{v}' if v!=None else 'refit')
  path=Path('ensemble')/src.relative_to('internal')
  path.mkdir(parents=True,exist_ok=True)
  if (path/'done.json').exists():continue
  name,seed=p.name.split('_');seed=int(seed)
  cfg=json.loads(Path('settings.json').read_text())[0]
  cfg.update(variant=name,setting=0,reg=0,seed=seed,heads=2 if name.startswith('Two') or name=='Heads' else 1)
  torch.manual_seed(seed)
  net=Variant(cfg).cuda()
  opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
  E=int(np.median([json.loads(f.read_text())['epoch'] for f in p.glob('inner*/summary.json')]))
  old=json.loads((src/'summary.json').read_text())['epoch']
  if v is None:assert E==old
  end=max(old,20,math.ceil(1.5*E))
  preds=[];fits=[];states=[]
  with (path/'epochs.csv').open('w') as stream:
   writer=csv.writer(stream);writer.writerow(['epoch','train_loss','train_auc','train_c','val_loss','val_auc','val_c'])
   for epoch in range(1,end+1):
    net.train();opt.zero_grad();loss=tr.loss(net(tr));loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
    net.eval()
    with torch.no_grad():
     a=net(tr);z=net(va)
     writer.writerow([epoch,float(tr.loss(a)),*scores(a,tr),float(va.loss(z)),*scores(z,va)])
     preds.append(z.cpu().numpy());fits.append(a.cpu().numpy())
     states.append({k:w.cpu() for k,w in net.state_dict().items()})
  ref=np.load(src/'validation.npz')
  assert np.array_equal(ref['ids'],va.ids)
  err=float(np.max(abs(preds[old-1]-ref['z'])))
  torch.save(dict(states=states,settings=cfg,stats=data.stats),path/'trajectory.pt')
  np.savez_compressed(path/'scores.npz',ids=va.ids,z=preds,e=va.e,t=va.t,cnn=va.binary,fit=fits,train_ids=tr.ids)
  (path/'done.json').write_text(json.dumps(dict(E=E,old=old,error=err,end=end)))
  print(p,v,E,err)
 del data,tr,va
