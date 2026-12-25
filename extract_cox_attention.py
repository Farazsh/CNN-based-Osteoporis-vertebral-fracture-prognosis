"""Generate fold-matched stage 2/3 tokens and replay saved validation log hazards."""
from pathlib import Path
import numpy as np,sys,json,csv,hashlib
from load_seresnet50 import torch,load_seresnet50
fold=int(sys.argv[1])
root=Path('survival_outputs')
C=root/'cox_encoder'
winner=max((r for r in csv.DictReader((C/'ranking.csv').open()) if r['method']=='full'),key=lambda r:float(r['binary_auc']))
assert winner['candidate']=='full10'
D=C/winner['candidate']
H=root/'attention_cox_hpo'/f'cache{fold}'
H.mkdir(exist_ok=True)
src=json.loads((C/'source.json').read_text())
assert hashlib.sha256(Path(src['labels']).read_bytes()).hexdigest()==src['sha256']
rows=list(csv.DictReader(open(src['labels']),delimiter=';'))
assert [r['Filename'] for r in rows]==[r['Filename'] for r in csv.DictReader((root/'extracted_features/metadata.csv').open())]
file=D/f'fold{fold}.pt'
ck=torch.load(file,map_location='cpu',weights_only=True)
assert ck['fold']==fold and ck['config']['first']==0 and ck['config']['pool']=='mean'
model=load_seresnet50()
model.load_state_dict(ck['encoder'],strict=True)
model=model.cuda().to(memory_format=torch.channels_last_3d).eval()
a=np.load(C/'patches.npy',mmap_mode='c')
assert len(a)==len(rows)==7155
arr=torch.from_numpy(a).to('cuda',dtype=torch.bfloat16)
maps={k:np.empty((len(a),n,c),dtype=np.float16) for k,n,c in [(2,216,512),(3,27,1024)]}
val={}
for i,r in enumerate(rows):
 if int(r['Dataset'])==fold and float(r['TimeToFrax'])>0:val.setdefault(r['SubjectID'],[]).append(i)
idx=[i for v in val.values() for i in v]
other=sorted(set(range(len(a)))-set(idx))
with torch.no_grad():
 feats=[]
 for phase in [idx,other]:
  for j in range(0,len(phase),64):
   part=phase[j:j+64]
   x=arr[part].contiguous(memory_format=torch.channels_last_3d)
   with torch.autocast('cuda',dtype=torch.bfloat16):
    for k in range(5 if phase is idx else 4):
     x=getattr(model,f'layer{k}')(x)
     if k in maps:maps[k][part]=x.flatten(2).transpose(1,2).half().cpu().numpy()
   if phase is idx:feats.append(x.float().mean((2,3,4)))
 f=torch.cat(feats)
 pooled=torch.stack([q.mean(0) for q in f.split([len(v) for v in val.values()])])
 pred=torch.nn.functional.linear(pooled,ck['head'].cuda()).flatten().cpu().numpy()
saved=list(csv.DictReader((D/f'fold{fold}.csv').open()))
assert list(val)==[r['SubjectID'] for r in saved]
err=float(abs(pred-np.array([float(r['log_hazard']) for r in saved])).max())
print('replay',fold,err,flush=True)
assert err<1e-4
for k,tokens in maps.items():
 assert np.isfinite(tokens).all()
 p=H/f'layer{k}';p.mkdir(exist_ok=True)
 for j,chunk in enumerate(np.array_split(tokens,4)):np.save(p/f'part{j}.npy',chunk)
(H/'verified.json').write_text(json.dumps(dict(fold=fold,encoder=str(file),epoch=ck['epoch'],sha256=hashlib.sha256(file.read_bytes()).hexdigest(),max_error=err)))
