from spatial import *
fold=int(sys.argv[1])
root=Path('ensemble')/f'outer{fold}'
data=Cohort(fold,'Frozen')
g=data.val
@torch.no_grad()
def run(p):
 path=p/'refit'
 E=json.loads((path/'done.json').read_text())['E']
 windows={'Wide':(max(1,round(2*E/3)),math.ceil(1.5*E)),'Centered':(max(1,round(.75*E)),math.ceil(1.25*E)),'Trailing':(max(1,round(.5*E)),E),'Late':(E,math.ceil(1.5*E))}
 rows=[]
 for q in sorted(p.glob('inner*')):
  with np.load(q/'scores.npz') as d:
   l,r=np.where((d['e']&d['cnn'])[:,None]&(~d['e']&d['cnn'])[None,:])
   def auc(z):
    v=z[l]-z[r];return float(((v>0)+.5*(v==0)).mean())
   rows.append({k:auc(d['z'][a-1:b].mean(0)) for k,(a,b) in windows.items()})
 assert len(rows)==3
 chosen=max(windows,key=lambda k:np.mean([r[k] for r in rows]))
 (path/'selection.json').write_text(json.dumps(dict(inner=rows,chosen=chosen)))
 d=np.load(path/'scores.npz')
 assert np.array_equal(d['ids'],g.ids)
 z=d['z']
 ck=torch.load(path/'trajectory.pt',map_location='cpu',weights_only=False)
 net=Variant(ck['settings']).cuda().eval()
 results=[];pred={}
 def record(method,a,b,v):
  v=gpu(v);pred[method]=v.cpu().numpy()
  results.append([method,a,b,*scores(v,g),float(g.loss(v)),chosen,E])
 record('Single',E,E,z[E-1]);record('Fixed20',20,20,z[19])
 for k,(a,b) in windows.items():record(k,a,b,z[a-1:b].mean(0))
 record('InnerChoice',*windows[chosen],pred[chosen])
 a,b=windows['Wide']
 record('Last',b,b,z[b-1])
 for k,decay in [('SWA',0),('EMA80',.8),('EMA90',.9)]:
  states=ck['states'][a-1:b]
  avg=copy.deepcopy(states[0])
  for i,s in enumerate(states[1:],2):
   for key,w in avg.items():
    if w.is_floating_point():w.lerp_(s[key],1-decay if decay else 1/i)
    else:assert torch.equal(w,s[key])
  net.load_state_dict(avg)
  record(k,a,b,net(g))
  torch.save(dict(state=avg,settings=ck['settings'],stats=ck['stats']),path/(k+'.pt'))
 np.savez_compressed(path/'ensemble.npz',ids=g.ids,t=g.t,e=g.e,cnn=g.binary,**pred)
 with (path/'metrics.csv').open('w') as f:
  w=csv.writer(f);w.writerow(['Method','Start','End','AUC','C','Loss','Chosen','E']);w.writerows(results)
 print(p,chosen)
for p in sorted(root.glob('*_*')):run(p)
