from spatial import *
class Cohort:
 def __init__(self,fold,enc,l2=False,inner=None):
  B=base/'extracted_features'
  src=Path(json.loads((B/'extraction_config.json').read_text())['labels'])
  src=src.with_name(src.stem+'_baseline_extended.csv')
  rows=list(csv.DictReader(src.open(),delimiter=';'))
  meta=list(csv.DictReader((B/'metadata.csv').open()))
  assert len(rows)==len(meta)==7155
  people={}
  for j,(r,m) in enumerate(zip(rows,meta)):
   assert all(r[k]==m[k] for k in ['Filename','SubjectID','Vertebra'])
   if float(r['TimeToFrax'])<=0:continue
   prev,pair=people.setdefault(r['SubjectID'],(r,[-1,-1]))
   assert all(prev[k]==r[k] for k in fields+['Dataset','TimeToFrax','IF10SQ1'])
   l=['L1','L2'].index(r['Vertebra']);assert pair[l]==-1;pair[l]=j
  data,index=zip(*people.values())
  self.index=np.array(index);self.ids=np.array(list(people))
  def col(k):return np.array([float(r[k] or 'nan') for r in data])
  tr=col('Dataset')!=fold
  self.time=np.minimum(col('TimeToFrax'),3653)
  self.event=col('IF10SQ1')==1
  ref={r['SubjectID']:r for r in csv.DictReader((base/'figures_en/oof.csv').open())}
  self.binary=np.array([ref[k]['cnn']=='True' for k in people])
  assert all(float(r[k])==float(ref[r['SubjectID']][k]) for r in data for k in ['Dataset','IF10SQ1','TimeToFrax'])
  assert len(data)==3654 and self.binary.sum()==2549 and self.event.sum()==92 and self.event[~tr].sum()==[22,23,23,24][fold]
  assert ((self.index>=0).all(1)).sum()==3499
  va=~tr
  if inner is not None:
   assert enc=="NestedCox" and inner!=fold
   va=col("Dataset")==inner;tr=tr&~va
  raw=np.stack([col(k) for k in fields],1)
  self.missing=np.isnan(raw)
  imp=np.array([np.nanmedian(a) if k in ['GIAGE1','HWBMI','TUDRPRWK'] else np.bincount(a[np.isfinite(a)].astype(int)).argmax() for k,a in zip(fields,raw[tr].T)])
  raw=np.where(self.missing,imp,raw);raw[:,8]=np.log1p(raw[:,8])
  mu,sd=raw[tr,:9].mean(0),raw[tr,:9].std(0)
  raw[:,:9]=(raw[:,:9]-mu)/sd
  self.raw=raw[:,:3]*sd[:3]+mu[:3];self.test=va;self.clin=raw
  self.stats=dict(fields=fields,impute=imp.tolist(),mean=mu.tolist(),std=sd.tolist())
  self.train=Group(tr,self);self.val=Group(va,self)
  key=''.join(str(i) for i in range(4) if i not in (fold,inner))
  parent=Path('nested_ft/enc')/key
  meta=json.loads((parent/'done.json').read_text())
  assert meta['folds']==key and meta['train']==tr.sum() and meta['events']==self.train.e.sum()
  assert set(col('Dataset')[tr])==set(map(int,key))
  for layer,n,c in [(3,27,1024)]:
   arr=np.load(parent/'tokens.npy')
   assert arr.shape==(7155,n,c) and np.isfinite(arr).all()
   for g,idx in [(self.train,tr),(self.val,va)]:
    x=gpu(arr[self.index[idx].clip(min=0)]).float()
    if g is self.train:
     mask=g.valid[:,:,None,None];count=mask.sum()*n
     mu=(x*mask).sum((0,1,2))/count
     sd=(((x-mu).square()*mask).sum((0,1,2))/count).sqrt().clamp_min(1e-5)
     self.stats[str(layer)]=[mu.cpu(),sd.cpu()]
    g.x[str(layer)]=x.sub_(mu).div_(sd).clamp_(-6,6).masked_fill_(~g.valid[:,:,None,None],0)
    del x
   del arr
  torch.cuda.empty_cache()
