from spatial import *
fold=int(sys.argv[1])
for enc in ['Frozen','Cox']:
 data=Cohort(fold,enc);tr,va=data.train,data.val
 for name in ['Free','Standard','Image','MIL','FastMIL','FastFree','Nonlinear']:
  for seed in [42,123,2026]:
   cfg=json.loads(Path('settings.json').read_text())[0]
   cfg.update(variant='MIL' if name=='Nonlinear' else name.replace('Fast',''),setting=0,reg=0,seed=seed)
   torch.manual_seed(seed)
   net=Variant(cfg).cuda()
   if name.startswith('Fast') or name=='Nonlinear':
    net.clin=(nn.Linear(11,1,bias=False) if name!='Nonlinear' else nn.Sequential(nn.Linear(11,8),nn.Tanh(),nn.Dropout(.3),nn.Linear(8,1,bias=False))).cuda()
    if name.startswith('Fast'):net.clin.weight.data.copy_(net.head.weight.data[:,16:])
    def split(module,args,out):
     x=args[0]
     return F.linear(x[:,:16],module.weight[:,:16])+net.clin(x[:,16:])
    net.head.register_forward_hook(split)
   opt=torch.optim.AdamW([dict(params=[p for k,p in net.named_parameters() if not k.startswith('clin.')],lr=cfg['lr']),dict(params=getattr(net,'clin',nn.Identity()).parameters(),lr=.01 if name=='Nonlinear' else .03)],weight_decay=cfg['wd'])
   dest=Path('fixed')/enc/f'{name}_{seed}'/f'fold{fold}';dest.mkdir(parents=True,exist_ok=True)
   with (dest/'epochs.csv').open('w') as stream:
    writer=csv.writer(stream);writer.writerow(['epoch','train_loss','train_auc','train_c','val_loss','val_auc','val_c'])
    for epoch in range(1,21):
     net.train();opt.zero_grad();loss=tr.loss(net(tr));loss.backward();nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True);opt.step()
     net.eval()
     with torch.no_grad():
      a=net(tr);z=net(va)
      writer.writerow([epoch,float(tr.loss(a)),*scores(a,tr),float(va.loss(z)),*scores(z,va)])
   torch.save(dict(state=net.state_dict(),name=name,fold=fold,settings=cfg,stats=data.stats,epoch=20),dest/'best.pt')
   np.savez(dest/'validation.npz',ids=va.ids,z=z.cpu().numpy(),e=va.e,t=va.t,cnn=va.binary)
   print(enc,name,seed,scores(z,va),flush=True)
