from evaluate import *
allci=[];stats={}
for enc in ['Frozen','Cox']:
 paths=list(out.glob(enc+'_pairs*.npz'))
 if len(paths)!=4:continue
 rng=np.random.default_rng(41127)
 for f in range(4):
  a=dict(np.load(out/f'{enc}_pairs{f}.npz'))
  n=len(a['e']);w=np.vstack([np.ones(n),rng.multinomial(n,np.full(n,1/n),size=2000)])
  for metric,(l,r) in zip(['auc','C'],pairs(a['t'],a['e'],a['b'])):
   V=np.vstack([np.ones(len(l)),a[metric]])
   y=np.vstack([(v[:,l]*v[:,r])@V.T for v in np.array_split(w,48)])
   for m,x in zip(a['models'],(y[:,1:]/y[:,0:1]*100).T):stats.setdefault((metric,enc,m),[]).append(x)
for (metric,enc,m),arr in stats.items():
 for e,h in [(enc,'Image'),(enc,'D'),(enc,'A1'),(enc,'Continue'),(enc,'Anchored'),(enc,'C0'),(enc,'B4'),(enc,'C7d'),(enc,'C7q'),(enc,'C7'),('Frozen',m)]:
  if (e,h)==(enc,m) or (metric,e,h) not in stats:continue
  x=np.mean(arr,0)-np.mean(stats[metric,e,h],0)
  allci.append([metric,enc,m,e,h,x[0],*np.percentile(x[1:],[2.5,97.5])])
ci=pd.DataFrame(allci,columns='metric encoder model reference_encoder reference delta low high'.split())
ci.to_csv(out/'paired.csv',index=False)
