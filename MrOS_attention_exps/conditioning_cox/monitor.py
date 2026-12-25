from audit import *
from charts import chart
while True:
 paths=sorted(Path('.').glob('*/*/result.json'))
 for entry in paths:
  p=entry.parent
  if not (p/'checkpoints.csv').exists():check(p)
  if not (p/'learning_curves.png').exists():chart(p);print(p,flush=True)
 if Path('STOP').exists() and len(paths)==len(list(Path('.').glob('*/*/result.json'))):break
 time.sleep(1)
