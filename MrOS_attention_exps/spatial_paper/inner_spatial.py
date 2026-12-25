from variants import *
def js(p,q):
 m=(p+q)*.5
 return sum((x*((x+1e-10)/(m+1e-10)).log()).sum(-1)*.5 for x in [p,q])
def load(enc,fold,seed):
 ck=torch.load(f'internal/outer{fold}/Free_{seed}/refit/best.pt',map_location='cuda',weights_only=True)
 net=Variant(ck['settings']).cuda();net.load_state_dict(ck['state']);return net.eval()
def scores(a,g):return ranking(a,g.comp).cpu().tolist()
@torch.no_grad()
def main(fold,enc):
 co=Cohort(fold,enc);g=co.val;stats=co.stats
 dest=Path('inner_maps')/enc;dest.mkdir(parents=True,exist_ok=True)
 rows=[];maps=[]
 for seed in [42,123,2026]:
  net=load(enc,fold,seed)
  z=net.project(g)['3']
  def display():
   a,w,gt=net(g,z=z,info=True)
   return a,w,(gt.unsqueeze(-1)*w).sum(1)
  a,w,p=display()
  np.testing.assert_allclose(a.cpu(),np.load(f'internal/outer{fold}/Free_{seed}/refit/validation.npz')['z'],atol=1e-6)
  maps.append(p)
  info=dict(attention=p,per_query=w,score=a)
  def record(test,b,change=None,rep=0):
   rows.append([enc,seed,fold,test,rep,*scores(b,g),float((a-b).abs().mean()),float(change.mean()) if change is not None else ''])
  record('Original',a)
  orig=g.c.clone();missing=g.m.clone()
  for j,name in enumerate(labels):
   # swap each clinical variable including missing status, holding the others fixed
   ix=torch.arange(len(a),device='cuda').roll(47)
   g.c[:,j]=orig[ix,j];g.m[:,j]=missing[ix,j]
   b,v,r=display()
   record('Swap '+name,b,js(p,r))
   record('Query '+name,b,js(w[:,j],v[:,j]))
   g.c.copy_(orig);g.m.copy_(missing)
  for age in [70,80]:
   g.c[:,0]=(age-stats['mean'][0])/stats['std'][0];g.m[:,0]=0
   b,_,r=display();record('Age '+str(age),b,js(p,r));info['map'+str(age)]=r;info['score'+str(age)]=b
  g.c.copy_(orig);g.m.copy_(missing)
  torch.manual_seed(8000+fold)
  for j in range(20):
   rand=torch.rand_like(orig)
   for rate in [.1,.3,1.]:
    mask=rand<rate
    for i in range(10):
     v=stats['impute'][i]
     if i==8:v=math.log1p(v)
     if i!=9:v=(v-stats['mean'][i])/stats['std'][i]
     g.c[mask[:,i],i]=v
    g.m[mask]=1
    record('Missing '+str(rate),display()[0],rep=j)
    g.c.copy_(orig);g.m.copy_(missing)
  # Exclude invalid vertebrae. Replace selected projected content with its train mean, retaining position.
  valid=g.valid.repeat_interleave(27,1)
  for j in range(32):
   for kind,s in [('Top',p),('Bottom',-p),('Random',torch.rand_like(p))]:
    if j and kind!='Random':continue
    ix=s.masked_fill(~valid,-torch.inf).argsort(1,descending=True)
    for k in [3,9]:
     mask=torch.zeros_like(valid).scatter_(1,ix[:,:k],True)
     masked=torch.where(mask.view(len(p),2,27,1),net.coord(net.pos3),z)
     record(kind+str(k),net(g,z=masked),rep=j)
  np.savez_compressed(dest/f'{fold}_{seed}.npz',**{k:v.cpu().numpy() for k,v in info.items()})
 with open(dest/f'{fold}.csv','w') as f:
  wr=csv.writer(f);wr.writerow(['encoder','seed','fold','test','repeat','auc','c','mean_abs_score_change','js_nats']);wr.writerows(rows)
 print(enc,fold,len(rows),flush=True)
if __name__=='__main__':
 for enc in ['Frozen']:main(int(sys.argv[1]),enc)
