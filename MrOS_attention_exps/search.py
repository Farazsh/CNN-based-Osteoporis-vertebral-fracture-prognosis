from pathlib import Path
import json,time,optuna,numpy as np,fcntl
lock=open('schedule.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def atomic(path,t):
 p=Path(path);p.with_suffix('.tmp').write_text(t);p.with_suffix('.tmp').replace(p)
def run(name,c):
 path=Path(name);path.mkdir(parents=True,exist_ok=True)
 conf=path/'config.json'
 if conf.exists():assert c==json.loads(conf.read_text()),name
 else:atomic(conf,json.dumps(c,indent=2))
 atomic('active.txt',name)
 print(time.ctime(),name,c,flush=True)
 start=time.time()
 while len(list(path.glob('fold*/metrics.json')))!=4:
  if time.time()-start>300:raise TimeoutError(name)
  time.sleep(.25)
 vals=[json.loads(p.read_text()) for p in sorted(path.glob('fold*/metrics.json'))]
 scores={k:float(np.mean([v[k] for v in vals])) for k in ['val_auc','val_c']}
 scores['objective']=(scores['val_auc']+scores['val_c'])/2
 atomic(path/'result.json',json.dumps(scores))
 print('saved',name,scores,flush=True)
 return scores['objective']
def optimize(folder,prefix,arch,n):
 study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=8))
 results=[]
 for i in range(n):
  name=f'{folder}/{prefix}{i:02d}'
  conf=Path(name)/'config.json'
  if conf.exists():study.enqueue_trial(json.loads(conf.read_text()))
  elif folder=='search' and i<=3:study.enqueue_trial(dict(vdrop=[0,.1,.2,.3][i]))
  t=study.ask()
  c=dict(seed=42,dim=t.suggest_categorical('dim',[4,8,16,32]),heads=t.suggest_categorical('heads',[1,2]) if arch>=4 else 1,
   lr=t.suggest_float('lr',.0002,.005,log=True),wd=t.suggest_float('wd',.001,.2,log=True),
   dropout=t.suggest_float('dropout',.1,.5),image_dropout=t.suggest_float('image_dropout',0,.3),
   norm=t.suggest_categorical('norm',[False,True]),weighted=t.suggest_categorical('weighted',[False,True]) if arch>=5 else False,
   vdrop=t.suggest_categorical('vdrop',[0.,.1,.2,.3]) if folder=='search' else 0.)
  c['arch']=11 if c['vdrop'] else arch
  score=run(name,c);study.tell(t,score);results.append((score,name,c))
 return sorted(results,reverse=True)
results=optimize('search','H',10,32)
_,ref,settings=next(x for x in results if x[2]['vdrop']>0)
atomic('reference.json',json.dumps({'path':ref,'settings':settings,'best_overall':results[0][1]}))
ranking=[]
for arch in range(1,12):
 values=[]
 for seed in [42,123,2026]:
  cfg=dict(settings,arch=arch,seed=seed,vdrop=settings['vdrop'] if arch==11 else 0.)
  if arch<5:cfg['weighted']=False
  if arch<4:cfg['heads']=1
  values.append(run(f'matched/A{arch:02d}_seed{seed}',cfg))
 if 3<=arch<=9:ranking.append((float(np.mean(values)),arch))
for _,arch in sorted(ranking,reverse=True)[:2]:
 optimize('competitors',f'A{arch:02d}_T',arch,16)
assert len(list(Path('.').glob('*/*/result.json')))==97
atomic('TRAINED.txt',time.ctime())
Path('STOP').touch()
