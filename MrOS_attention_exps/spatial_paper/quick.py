import pandas as pd,json,sys
from pathlib import Path
df=pd.DataFrame([dict(enc=f.parts[1],name=f.parts[2].split('_')[0],fold=f.parts[3],**json.loads(f.read_text())) for f in Path(sys.argv[1]).glob('*/*/*/metrics.json')])
print(df.groupby(['enc','name']).agg({'val_auc':['count','mean'],'val_c':'mean','best_epoch':'mean'}).round(5))
