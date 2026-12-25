from pathlib import Path
import random,json,statistics
P=Path('ten/plan.json')
if P.exists():raise SystemExit('Existing plan kept')
seeds=random.SystemRandom().sample(range(1000000000,4294967296),10)
plan={'seeds':seeds,'bootstrap':random.SystemRandom().randrange(1000000000,4294967296),'B':5000,'models':['Image','C0','C7d','C7q','C7','C6']}
def read(p):return json.loads(p.read_text())
for enc,src in [('Frozen','fresh'),('Cox','nested_ft')]:
 plan[enc]=[]
 for f in range(4):
  d=Path(src)/f'outer{f}'
  img=read(d/'locked.json')['winners']['Image']
  r=read(Path('residual')/enc/'P3/B4'/f'outer{f}'/'locked.json')
  plan[enc].append(dict(settings=read(d/'grid.json')[img['trial']],image_trial=img['trial'],E=statistics.median(img['duration'].values()),adapt_trial=r['trial'],center=r['center']))
P.write_text(json.dumps(plan,indent=2));print(seeds)
