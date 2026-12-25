"""Validation-only diagnostics of A11. Permute the observed and missingness tokens together."""
from model import *
from itertools import combinations
@torch.inference_mode()
def main(fold):
 co=Cohort(fold);g=co.val;dest=Path('analysis');dest.mkdir(exist_ok=True)
 patterns=[]
 with (dest/f'permutations{fold}.csv').open('w') as stream:
  w=csv.writer(stream);w.writerow(['fold','seed','predictor','repeat','AUROC_drop_pp','C_drop_pp'])
  for seed in [42,123,2026]:
   D=Path('matched')/f'A11_seed{seed}'/f'fold{fold}'
   ck=torch.load(D/'best.pt',map_location='cuda',weights_only=True)
   net=Model(ck['settings']).cuda();net.load_state_dict(ck['state']);net.eval()
   images=net.project(g)
   z,weights=net(g,images=images,inspect=True)
   np.testing.assert_allclose(z.cpu().numpy(),np.load(D/'validation.npz')['z'],atol=1e-6)
   # Population maps condition on paired participants to keep both levels represented.
   paired=g.valid.all(1)
   assert not weights['vertebra'][~g.valid].any()
   maps={k:v[paired].mean(0).cpu().numpy() for k,v in weights.items()}
   np.savez(dest/f'maps{fold}_{seed}.npz',**maps,n=int(paired.sum()))
   patterns.append({k:weights[k].mean(2)[paired].reshape(int(paired.sum()),-1).cpu().numpy() for k in ['spatial2','spatial3','scale','vertebra']})
   baseline=ranking(z,g.comp)
   for j,label in enumerate(labels):
    rng=np.random.default_rng(20261222+fold)
    permuted=[]
    for rep in range(100):
     scores=[]
     for ix,sub in enumerate([np.flatnonzero(g.binary),np.arange(len(g.ids))]):
      idx=np.arange(len(g.ids));idx[sub]=rng.permutation(sub)
      c=g.c.clone();m=g.m.clone()
      ids=gpu(idx)
      c[:,j]=g.c[ids,j];m[:,j]=g.m[ids,j]
      scores.append(ranking(net(g,clinical=(c,m),images=images),g.comp)[ix])
     permuted.append(torch.stack(scores))
    for rep,drop in enumerate(((baseline-torch.stack(permuted))*100).tolist()):
     w.writerow([fold,seed,label,rep,*drop])
    stream.flush()
   print(fold,seed,'completed')
 # Mean total variation per distribution, comparing seeds within the same man.
 with (dest/f'stability{fold}.csv').open('w') as stream:
  w=csv.writer(stream);w.writerow(['fold','component','seed_pair','mean_TV','median_TV','n'])
  for i,j in combinations(range(3),2):
   for k in patterns[i]:
    tv=.5*np.abs(patterns[i][k]-patterns[j][k]).sum(1)/(2 if k!='vertebra' else 1)
    w.writerow([fold,k,f'{[42,123,2026][i]} vs {[42,123,2026][j]}',tv.mean(),np.median(tv),len(tv)])
if __name__=='__main__':main(int(sys.argv[1]))
