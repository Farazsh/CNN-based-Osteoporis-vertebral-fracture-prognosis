from nested_data import *
f=int(sys.argv[1])
data=Cohort(f,'NestedCox')
assert set(data.train.ids).isdisjoint(data.val.ids)
with torch.no_grad():
 for p in Path(f'nested_ft/outer{f}').glob('*/*/*/refit'):
  r=json.loads((p/'result.json').read_text())
  ck=torch.load(p/'trajectory.pt',map_location='cpu',weights_only=False)
  net=Variant(ck['settings']).cuda().eval()
  ref=np.load(p/'scores.npz')
  assert np.array_equal(data.val.ids,ref['ids'])
  out=[]
  for group,g in [('train',data.train),('test',data.val)]:
   z=[]
   for ep,state in enumerate(ck['states'],1):
    net.load_state_dict(state)
    z.append(net(g).cpu().numpy())
   wide=np.mean(z[r['start']-1:],axis=0)
   if group=='test':
    err=float(np.max(abs(wide-ref['z'])))
    assert err<1e-6
   for k,x in [('wide',wide),('start',z[r['start']-1]),('median',z[int(r['E'])-1]),('end',z[-1])]:
    a,c=scores(gpu(x),g)
    out.append(dict(model=r['model'],fold=f,seed=r['seed'],trial=r['trial'],E=r['E'],group=group,method=k,AUC=a*100,C=c*100,n=len(g.ids),events=int(g.e.sum()),cnn=int(g.binary.sum())))
  print(p,err)
  Path(f"nested_ft/gap/{f}_{r['model']}_{r['seed']}.json").write_text(json.dumps(out))
