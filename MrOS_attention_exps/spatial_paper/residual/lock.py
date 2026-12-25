import os
from pathlib import Path
import hashlib,json
root=Path('residual')
assert json.loads(Path(os.environ['MROS_SPLIT_JSON']).read_text())['test']==[]
files=[]
for enc,src in [('Frozen','fresh'),('Cox','nested_ft')]:
 for f in range(4):
  for s in [42,123,2026]:
   p=next(Path(src).glob(f'outer{f}/Image/*/{s}/refit'))
   files.extend([p/'trajectory.pt',p/'result.json'])
   for name in ['C0','C6','C7d','C7q']:
    p=next((root/enc).glob(f'P*/{name}/outer{f}/outer/{s}'))
    files.extend([p/'traj.pt',p/'done.json'])
  if enc=='Cox':files.append(Path('nested_ft/enc')/'0123'.replace(str(f),'')/'encoder.pt')
files.extend([Path(json.loads(Path('../../survival_outputs/extracted_features/extraction_config.json').read_text())['checkpoint']),Path('model.py'),Path('variants.py'),*root.glob('*.py'),root/'independent_test.txt'])
with (root/'locked.sha256').open('w') as stream:
 for p in sorted(files):
  stream.write(hashlib.sha256(p.read_bytes()).hexdigest()+'  '+str(p)+'\n')
