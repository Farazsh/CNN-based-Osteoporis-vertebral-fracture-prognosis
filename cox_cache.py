"""Build ordered 47^3 patch inputs once for both searches."""
from extract_vertebral_features import *
from pathlib import Path
out=Path('survival_outputs/cox_encoder')
cfg=json.loads((out.parent/'extracted_features/extraction_config.json').read_text())
assert hashlib.sha256(default_checkpoint().read_bytes()).hexdigest()==cfg['checkpoint_sha256']
names,_=manifest(LABELS,Path(cfg['patches']))
rows=list(csv.DictReader(LABELS.open(),delimiter=';'))
ref={r['SubjectID']:r for r in csv.DictReader((out.parent/'figures_en/oof.csv').open())}
assert len(ref)==3654
for r in rows:
 if float(r['TimeToFrax'])>0:
  assert all(float(r[k])==float(ref[r['SubjectID']][k]) for k in ['Dataset','IF10SQ1','TimeToFrax'])
data=Patches(Path(cfg['patches']),names)
arr=np.lib.format.open_memmap(out/'tmp.npy',mode='w+',dtype='float32',shape=(len(names),1,47,47,47))
for i,b in enumerate(DataLoader(data,batch_size=32,num_workers=8)):
 arr[32*i:32*i+len(b)]=b.numpy()
 if i%50==0:print(i,flush=True)
arr.flush()
(out/'tmp.npy').replace(out/'patches.npy')
(out/'source.json').write_text(json.dumps(dict(labels=str(LABELS),sha256=hashlib.sha256(LABELS.read_bytes()).hexdigest(),checkpoint=cfg['checkpoint_sha256'],patches=len(names))))
