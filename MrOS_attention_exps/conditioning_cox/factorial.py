"""Cross all validation images and clinical queries within fold. No refit or outcome-based donor choice."""
from frozen_variants import *
from frozen_fit import train as fit_frozen
def metric(z,pp):
 vals=[]
 for (l,r),tol in zip(pp,[0,1e-8]):
  ix=np.arange(len(l))
  for j in range(0,len(z),128):
   diff=z[j:j+128,l]-z[j:j+128,r]
   vals.append(((diff>tol).float()+.5*(diff.abs()<=tol).float()).mean(-1))
 return torch.cat(vals).cpu().numpy().reshape(2,len(z)).T
@torch.no_grad()
def run():
 fold=int(sys.argv[1]);co=Cohort(fold);g=co.val
 out=Path('factorial');out.mkdir(exist_ok=True)
 winners=json.loads(Path('winners.json').read_text())
 for n in [0]:
  for seed in [42,123,2026]:
   path=Path(f'factorial/Frozen_S{seed}/fold{fold}')
   with torch.enable_grad():fit_frozen(co,fold,path.parent)
   ck=torch.load(path/'best.pt',map_location='cuda',weights_only=True)
   net=Variant(ck['settings']).cuda();net.load_state_dict(ck['state']);net.eval()
   z=net.features(g);N=len(z);d=net.d
   baseline,w0=net(g,z=z,return_attention=True)
   np.testing.assert_allclose(baseline.cpu(),np.load(path/'validation.npz')['z'],atol=1e-6)
   c=torch.cat([g.c[:,:9],F.one_hot(g.c[:,9].long(),3).float()[:,1:]],1)
   direct=c@net.head.weight[0,d:]
   q=net.query(g.c,g.m)
   # Rows are CT recipients, columns supply the ten clinical queries as a unit.
   grid=[]
   for start in range(0,N,20):
    y=z[start:start+20];b=len(y)
    qq=q.reshape(1,N*10,d).expand(b,-1,-1)
    a,_=net.attention(qq,y,g.valid[start:start+20].repeat_interleave(27,1))
    v,_=weighted(a.reshape(b,N,10,d),2,net.qg)
    grid.append(v@net.head.weight[0,:d])
   grid=torch.cat(grid).double()
   full=grid.diagonal()+direct
   torch.testing.assert_close(full,baseline.double(),rtol=1e-5,atol=1e-5)
   # Validate a complete query exchange against the original forward pass.
   shift=torch.arange(N,device='cuda').roll(1)
   torch.testing.assert_close(grid[torch.arange(N),shift]+direct,net(g,z=z,source=shift).double(),rtol=1e-5,atol=1e-5)
   avg=grid.mean();im=grid.mean(1);cl=grid.mean(0)-avg
   additive=im+cl+direct
   residual=grid-im[:,None]-cl[None,:]
   assert float(residual.mean(0).abs().max())<1e-6
   interaction_fraction=float(residual.var()/(grid+direct[None,:]).var())
   rng=np.random.default_rng(42+fold)
   binix=np.flatnonzero(g.binary);rep=500
   shuffled=[]
   for sub in [binix,np.arange(N)]:
    perms=np.tile(np.arange(N),(rep,1))
    for k in range(rep):perms[k,sub]=rng.permutation(sub)
    shuffled.append(grid[torch.arange(N,device='cuda'),gpu(perms)]+direct)
   sm=metric(torch.cat(shuffled),g.comp)
   shuffle=np.column_stack([sm[:rep,0],sm[rep:,1]])
   tv=[]
   for k in range(50):
    _,w=net(g,z=z,source=gpu(rng.permutation(N)),return_attention=True)
    tv.append(float(.5*(w-w0).abs().sum(-1).mean()))
   dest=out/f'C{n:02}_S{seed}_F{fold}'
   np.savez(dest.with_suffix('.npz'),full=baseline.cpu().numpy(),additive=additive.cpu().numpy(),avg_query=(im+direct).cpu().numpy(),no_direct=grid.diagonal().cpu().numpy(),shuffle=shuffle)
   data=dict(setting=n,seed=seed,fold=fold,interaction_variance_pct=100*interaction_fraction,attention_TV=np.mean(tv),mean_abs_interaction=float((additive-full).abs().mean()),mean_abs_query_effect=float((full-im-direct).abs().mean()),shuffle_auc=shuffle[:,0].mean(),shuffle_c=shuffle[:,1].mean())
   dest.with_suffix('.json').write_text(json.dumps(data,default=float))
   print(data,flush=True)
run()
