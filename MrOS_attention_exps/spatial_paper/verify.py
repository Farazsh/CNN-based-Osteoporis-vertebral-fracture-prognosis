from audit import *
from charts import chart
for phase in sys.argv[1:]:
 for p in sorted(Path(phase).glob('*/*_*')):
  if not p.is_dir():continue
  check(p)
  if not (p/'learning_curves.png').exists():chart(p)
  print(p,flush=True)
