import json,time,random
from pathlib import Path
import numpy as np
rng=random.Random(826)
modes=['Patient','Constant10','ImageMIL','Global','NoResidual','ShuffleTrain','NoPosition','MIL_CT']
ref=json.loads(Path('../../survival_outputs/attention_cox_hpo/t020/config.json').read_text())
assert ref.pop('layer')==3
settings=[dict(ref,arch=6,heads=1,vdrop=0.)]
for n in range(1,12):
 settings.append(dict(arch=6,dim=rng.choice([4,8,16,32]),heads=rng.choice([1,2]),lr=10**rng.uniform(np.log10(.0002),np.log10(.005)),wd=10**rng.uniform(-3,np.log10(.2)),dropout=rng.uniform(.1,.5),image_dropout=rng.uniform(0,.3),norm=rng.choice([False,True]),weighted=rng.choice([False,True]),vdrop=0.,seed=42))
settings.append(json.loads(Path('../matched/A06_seed42/config.json').read_text()))
Path('settings.json').write_text(json.dumps(settings,indent=2))
def run(variant,n,seed):
 p=Path(variant)/f'C{n:02}_S{seed}';p.mkdir(parents=True,exist_ok=True)
 cfg=dict(settings[n],variant=variant,seed=seed,setting=n)
 (p/'config.json').write_text(json.dumps(cfg,indent=2))
 Path('task.tmp').write_text(str(p));Path('task.tmp').replace('task')
 start=time.time()
 while len(list(p.glob('fold*/metrics.json')))!=4:
  time.sleep(.15)
  if time.time()-start>200:raise TimeoutError(str(p))
 rows=[json.loads(f.read_text()) for f in sorted(p.glob('fold*/metrics.json'))]
 scores={k:float(np.mean([r[k] for r in rows])) for k in ['val_auc','val_c']}
 scores['objective']=(scores['val_auc']+scores['val_c'])/2
 (p/'result.json').write_text(json.dumps(scores));print(time.ctime(),p,scores,flush=True)
 return scores['objective']
rank={k:[] for k in modes}
for n in range(12):
 for mode in modes:
  rank[mode].append(run(mode,n,42))
  if n==0:
   for s in [123,2026]:run(mode,n,s)
best={k:int(np.argmax(v)) for k,v in rank.items()}
Path('winners.json').write_text(json.dumps(best,indent=2))
for k,n in best.items():
 if n:
  for s in [123,2026]:run(k,n,s)
for mode in modes:
 for seed in [42,123,2026]:run(mode,12,seed)
Path('STOP').touch()
