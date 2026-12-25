from pathlib import Path
import numpy as np,json
logs=list(Path('nested_ft').glob('outer*/*/*/*/*/result.json'))
for p in logs:
 r=json.loads(p.read_text())
 x=np.loadtxt(p.parent/'epochs.csv',skiprows=1,delimiter=',',ndmin=2)
 assert len(x)==r['epochs'] and np.isfinite(x).all()
 if r['inner']!=None:
  assert x[:,5].argmax()+1==r['peak'] and x[:,5].max()==r['auc'] and r['epochs']==min(100,12+r['peak'])
 assert (p.parent/'trajectory.pt').stat().st_size>0
print(len(logs),'logs verified')
