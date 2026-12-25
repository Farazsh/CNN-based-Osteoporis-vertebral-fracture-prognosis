from pathlib import Path
import pandas as pd,json,sys
D=Path('residual')/sys.argv[1]/sys.argv[2]
r=pd.DataFrame([json.loads(p.read_text())[0] for p in D.glob('*/outer*/outer/*/done.json')])
print(len(r))
if len(r):
 r['gap']=r.train_auc-r.auc
 g=r.groupby(['name','outer'])[['train_auc','auc','gap','train_c','C']].mean()*100
 print(g.groupby('name').mean().round(3))
 print(g.auc.unstack().round(2))
 print(r.groupby(['name','outer']).center.mean().unstack())
