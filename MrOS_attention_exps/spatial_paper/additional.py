from pathlib import Path
s=Path('occlude.py').read_text()
a=s.index(' outputs={}')
b=s.index('  features=[]')
s=s[:a]+""" previous=np.load(dest/f'occlusion{fold}.npz')
 outputs={k:previous[k] for k in ['Replay','Top','Bottom','Random','Other']}
 tests=[]
 for j in range(5):
  ix=torch.randperm(len(g.c),generator=rng,device='cuda')
  prob=[]
  for net in nets:
   _,w,gt=net(g,source=ix,info=True)
   prob.append((w*gt.unsqueeze(-1)).sum(1))
  loc=torch.stack(prob).mean(0).reshape(-1,2,27)[g.valid].argmax(1)
  print('Different top location',float((loc!=maps.argmax(1)).float().mean()),flush=True)
  tests.append((f'Swap{j}',loc))
  tests.append((f'Rand{j}',torch.randint(27,(len(ct),),device='cuda',generator=rng)))
 prob=[]
 for seed in seeds:
  ck=torch.load(f'benchmark/{enc}/Image_{seed}/fold{fold}/best.pt',map_location='cuda',weights_only=True)
  net=Variant(ck['settings']).cuda();net.load_state_dict(ck['state']);net.eval()
  prob.append(net(g,info=True)[1][:,0])
 tests.append(('Image',torch.stack(prob).mean(0).reshape(-1,2,27)[g.valid].argmax(1)))
 for name,ids in tests:
"""+s[b:]
s=s.replace("np.savez(dest/f'occlusion{fold}.npz',**outputs)","np.savez(dest/f'extra{fold}.npz',**outputs)")
Path('extra.py').write_text(s)
