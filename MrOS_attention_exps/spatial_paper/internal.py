from spatial import *
fold=int(sys.argv[1])
root=Path('internal')/f'outer{fold}'
seeds=[42,123,2026]
names=['Free','Standard','Image','MIL','Heads','TwoStandard','TwoImage']
for v in [k for k in range(4) if k!=fold]+[None]:
 data=Cohort(fold,'Frozen',inner=v)
 tr,va=data.train,data.val
 assert not set(tr.ids)&set(va.ids)
 for name in names:
  for seed in seeds:
   cfg=json.loads(Path('settings.json').read_text())[0]
   cfg.update(variant=name,setting=0,reg=0,seed=seed,heads=2 if name.startswith('Two') or name=='Heads' else 1)
   p=root/f'{name}_{seed}';path=p/(f'inner{v}' if v!=None else 'refit')
   path.mkdir(parents=True,exist_ok=True)
   if (path/'summary.json').exists():continue
   torch.manual_seed(seed)
   net=Variant(cfg).cuda()
   opt=torch.optim.AdamW(net.parameters(),lr=cfg['lr'],weight_decay=cfg['wd'])
   stop=100 if v!=None else int(np.median([json.loads(f.read_text())['epoch'] for f in p.glob('inner*/summary.json')]))
   best=-1
   with (path/'epochs.csv').open('w') as stream:
    writer=csv.writer(stream);writer.writerow(['epoch','train_loss','train_auc','train_c','val_loss','val_auc','val_c'])
    for epoch in range(1,stop+1):
     net.train();opt.zero_grad();loss=tr.loss(net(tr));loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
     net.eval()
     with torch.no_grad():
      a=net(tr);row=[epoch,float(tr.loss(a)),*scores(a,tr)]
      if v!=None or epoch==stop:
       z=net(va);row+=[float(va.loss(z)),*scores(z,va)]
       if v==None or row[5]>best:
        chosen=epoch;best=row[5];state=copy.deepcopy(net.state_dict());keep=row
      writer.writerow(row)
      if v!=None and epoch-chosen>=12:break
   net.load_state_dict(state)
   with torch.no_grad():
    z=net(va);a=net(tr)
    assert abs(scores(z,va)[0]-best)<1e-8
    torch.save(dict(state=state,settings=cfg,stats=data.stats,epoch=chosen),path/'best.pt')
    np.savez_compressed(path/'validation.npz',ids=va.ids,z=z.cpu().numpy(),e=va.e,t=va.t,cnn=va.binary,train_ids=tr.ids,fit=a.cpu().numpy(),times=tr.t,events=tr.e)
    r=dict(model=name,seed=seed,outer=fold,inner=v,development=','.join(str(k) for k in range(4) if k not in [fold,v]),epoch=chosen,epochs=epoch,train_loss=keep[1],train_auc=keep[2],train_c=keep[3],val_loss=keep[4],val_auc=keep[5],val_c=keep[6],checkpoint=str(path/'best.pt'),epoch_log=str(path/'epochs.csv'))
    (path/'summary.json').write_text(json.dumps(r))
    print(v,name,seed,chosen,best,flush=True)
 del data,tr,va
