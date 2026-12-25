from fit import *
fold=int(sys.argv[1]);stage=sys.argv[2]
for enc in ['Frozen','Cox']:
 data=Cohort(fold,enc,stage=='scale')
 for name in sys.argv[3:]:
  for seed in [42,123,2026]:
   p=Path(stage)/enc/f'{name}_{seed}';p.mkdir(parents=True,exist_ok=True)
   cfg=json.loads(Path('settings.json').read_text())[0]
   cfg.update(seed=seed,variant=name,setting=0,arch={'L2':5,'Multi':7}.get(name,6),heads=2 if name=='Heads' or name.startswith('Two') else 1,vdrop=.25 if name=='Drop' else 0.,reg={'Free':0.,'Strong':.1}.get(name,.01 if name=='Anchor' else 0.))
   if fold==0:(p/'config.json').write_text(json.dumps(cfg))
   while not (p/'config.json').exists():time.sleep(.1)
   if not (p/f'fold{fold}/metrics.json').exists():train(data,fold,p)
 del data
