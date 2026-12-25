from data import *
from branch import Adapt
import sys
f=int(sys.argv[1]);enc=sys.argv[2];root=Path('residual')/enc
key='0123'.replace(str(f),'')
c=Cohort(key,enc);g=c.val
g.X=torch.cat([g.c[:,:9],F.one_hot(g.c[:,9].long(),3).float()[:,1:]],1)
rng=np.random.default_rng(152+f)
donors=[gpu(rng.permutation(len(g.ids))) for i in range(8)]
with torch.no_grad():
 for s in [42,123,2026]:
  path=next((Path('fresh' if enc=='Frozen' else 'nested_ft')/f'outer{f}').glob(f'Image/*/{s}/refit'))
  ck=torch.load(path/'trajectory.pt',map_location='cpu',weights_only=False)
  E=json.loads((path/'result.json').read_text())['E']
  n=Variant(ck['settings']).cuda().eval();n.load_state_dict(ck['states'][E-1])
  g.base=gpu(np.load(path/'scores.npz')['z'])
  g.anchor=n(g)
  refmap=n(g,info=True)[1][:,0].cpu().numpy()
  prior=next(path.parents[2].parent.glob(f'Free/*/{s}/refit'))
  prev=torch.load(prior/'trajectory.pt',map_location='cpu',weights_only=False)
  old=Variant(prev['settings']).cuda().eval()
  first=json.loads((prior/'result.json').read_text())['start']
  fits=[];zs=[]
  for state in prev['states'][first-1:]:
   old.load_state_dict(state);fits.append(old(c.train));zs.append(old(g))
  predd=torch.stack(zs).mean(0).cpu().numpy()
  np.testing.assert_allclose(predd,np.load(prior/'scores.npz')['z'],atol=2e-5)
  (root/'reference').mkdir(exist_ok=True)
  np.savez_compressed(root/'reference'/f'{f}_{s}.npz',fit=torch.stack(fits).mean(0).cpu().numpy(),z=predd,refmap=refmap,ids=g.ids)
  for field in ['cached','refmap']:
   if hasattr(g,field):delattr(g,field)
  for directory in sorted(root.glob(f'P*/*/outer{f}/outer/{s}')):
   p=directory
   if (p/'shuffle.npz').exists() or not (p/'done.json').exists():continue
   r=json.loads((p/'done.json').read_text())[0];name=r['name']
   if not name.startswith(('B','C','A','D')) or name in ['Continue','C0']:continue
   params=torch.load(p/'traj.pt',map_location='cpu',weights_only=False)
   if name.startswith('A'):
    from clinical import Clinical
    model=Clinical(name,r['trial']).cuda().eval()
   else:model=Adapt(n,name,r['trial']).cuda().eval()
   arr=[];query=[]
   for st in params['states'][r['start']-1:r['end']]:
    info=model.load_state_dict(st,strict=False)
    assert not info.unexpected_keys and all(k.startswith('ref.') for k in info.missing_keys)
    model.hold=False
    arr.append(torch.stack([model(g,perm=idx)[0] for idx in [None]+donors]))
    if name.startswith(("B","C")):
     model.hold=True
     query.append(torch.stack([model(g,perm=idx)[0] for idx in donors]))
   pred=torch.stack(arr).mean(0).cpu().numpy()
   ref=np.load(p/'scores.npz')
   np.testing.assert_allclose(pred[0],ref['z'],atol=2e-5)
   np.savez_compressed(p/'shuffle.npz',pred=pred,query=torch.stack(query).mean(0).cpu().numpy() if query else np.empty(0))
   print(name,s)
