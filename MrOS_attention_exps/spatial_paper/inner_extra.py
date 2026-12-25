from inner_spatial import *
sys.path.insert(0,str(Path('../..').resolve()))
from load_seresnet50 import load_seresnet50
@torch.inference_mode()
def run(fold,enc):
 co=Cohort(fold,enc);g=co.val;dest=Path('inner_maps')/enc
 seeds=[42,123,2026]
 nets=[load(enc,fold,j) for j in seeds]
 maps=gpu(np.mean([np.load(dest/f'{fold}_{j}.npz')['attention'] for j in seeds],axis=0)).reshape(-1,2,27)[g.valid]
 names=co.index[co.test][g.valid.cpu().numpy()]
 ct=gpu(np.load(base/'cox_encoder/patches.npy',mmap_mode='r')[names]).float().reshape(-1,1,47,47,47)
 model=load_seresnet50()
 if enc=='Cox':model.load_state_dict(torch.load(base/f'cox_encoder/full10/fold{fold}.pt',map_location='cpu',weights_only=True)['encoder'])
 model=model.cuda().eval()
 if enc=='Cox':model.to(memory_format=torch.channels_last_3d)
 mu,sd=[x.cuda() for x in co.stats['3']]
 grid=torch.cartesian_prod(*[torch.tensor([8,23,38],device='cuda')]*3)
 rng=torch.Generator(device='cuda').manual_seed(fold+46)
 previous=np.load(dest/f'occlusion{fold}.npz')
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
  ck=torch.load(f'internal/outer{fold}/Image_{seed}/refit/best.pt',map_location='cuda',weights_only=True)
  net=Variant(ck['settings']).cuda();net.load_state_dict(ck['state']);net.eval()
  prob.append(net(g,info=True)[1][:,0])
 tests.append(('Image',torch.stack(prob).mean(0).reshape(-1,2,27)[g.valid].argmax(1)))
 for name,ids in tests:
  features=[]
  for start in range(0,len(ct),32):
   x=ct[start:start+32]
   if ids is not None:
    center=grid[ids[start:start+len(x)]]
    masks=(torch.arange(47,device='cuda')-center[:,:,None]).abs()<=7
    mask=masks[:,0,:,None,None]&masks[:,1,None,:,None]&masks[:,2,None,None,:]
    x=torch.where(mask[:,None],x.mean((2,3,4),keepdim=True),x)
   if enc=='Cox':x=x.bfloat16().contiguous(memory_format=torch.channels_last_3d)
   with torch.autocast('cuda',dtype=torch.bfloat16,enabled=enc=='Cox'):
    for k in range(4):x=getattr(model,f'layer{k}')(x)
   features.append(x.flatten(2).transpose(1,2).half().float())
  g.x['3'][g.valid]=((torch.cat(features)-mu)/sd).clamp(-6,6)
  outputs[name]=np.stack([n(g).cpu().numpy() for n in nets])
  if ids is None:
   before=np.stack([np.load(dest/f'{fold}_{j}.npz')['score'] for j in seeds])
   print(enc,fold,'replay MAE',abs(before-outputs[name]).mean(),flush=True)
   assert abs(before-outputs[name]).mean()<.03
  print(enc,fold,name,flush=True)
 np.savez(dest/f'extra{fold}.npz',**outputs)
for enc in ['Frozen']:run(int(sys.argv[1]),enc)
