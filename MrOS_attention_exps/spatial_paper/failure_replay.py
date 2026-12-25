from spatial import *
f=int(sys.argv[1]);g=Cohort(f,'Frozen').val
with torch.no_grad():
 for p in Path(f'fresh/outer{f}/Free').glob('*/*/refit'):
  r=json.loads((p/'result.json').read_text())
  ck=torch.load(p/'trajectory.pt',map_location='cpu',weights_only=False)
  net=Variant(ck['settings']).cuda().eval()
  ref=np.load(p/'scores.npz')
  assert np.array_equal(g.ids,ref['ids'])
  parts=[]
  for state in ck['states'][r['start']-1:]:
   net.load_state_dict(state)
   z=torch.cat(list(net.project(g).values()),2)
   c,m=g.c,g.m
   y=net(g,z=z)
   dr=torch.cat([c[:,:9],F.one_hot(c[:,9].long(),3).float()[:,1:]],1) * net.head.weight[:,net.d:]
   g.c=torch.zeros_like(c);g.m=torch.zeros_like(m)
   base_score=net(g,z=z)
   pred=dict(full=y,base=base_score,add=base_score+dr.sum(1),attention=y-dr.sum(1))
   for j,k in enumerate(fields):
    g.c=c.clone();g.m=m.clone();g.c[:,j]=0;g.m[:,j]=0
    pred[k]=net(g,z=z)
   g.c=c;g.m=m
   parts.append({k:v.cpu().numpy() for k,v in pred.items()})
  result={k:np.mean([x[k] for x in parts],0) for k in pred}
  err=np.max(abs(result['full']-ref['z']))
  assert err<1e-5
  np.savez_compressed(f"fresh/errors/f{f}_{r['seed']}.npz",ids=g.ids,**result)
  print(f,r['seed'],err)
