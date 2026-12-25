import sys,json,hashlib
from extract_vertebral_features import *
base=Path('survival_outputs/extracted_features')
dest=base.parent/'attention_hpo'
cfg=json.loads((base/'extraction_config.json').read_text())
part=int(sys.argv[1])
names,_=manifest(Path(cfg['labels']),Path(cfg['patches']))
assert hashlib.sha256(Path(cfg['checkpoint']).read_bytes()).hexdigest()==cfg['checkpoint_sha256']
model=load_seresnet50(cfg['checkpoint'],'cuda').eval()
idx=np.array_split(np.arange(len(names)),4)[part]
loader=DataLoader(Patches(Path(cfg['patches']),[names[i] for i in idx]),batch_size=32,num_workers=3,pin_memory=True)
a=np.empty((len(idx),27,1024),dtype=np.float16)
with torch.no_grad():
 for j,b in enumerate(loader):
  f=model.layer3(model.layer2(model.layer1(model.layer0(b.cuda()))))
  a[j*32:j*32+len(b)]=f.flatten(2).transpose(1,2).cpu().numpy()
  if j%15==0:print(part,j,flush=True)
ref=np.load(base/'layer3.npy')[idx]
err=np.linalg.norm(a.mean(1,dtype=np.float32)-ref)/np.linalg.norm(ref)
print('relative error vs pooled cache',err)
assert err<0.002 and np.isfinite(a).all()
np.save(dest/f'part{part}.npy',a)
