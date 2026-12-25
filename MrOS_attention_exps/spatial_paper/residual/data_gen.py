from pathlib import Path
src=Path('nested_data.py').read_text()
s=src[:src.index('  va=~tr')].replace('fold,enc,l2=False,inner=None','key,enc').replace("tr=col('Dataset')!=fold","tr=np.isin(col('Dataset'),list(map(int,key)))").replace(' and self.event[~tr].sum()==[22,23,23,24][fold]','')+'''  self.fold=col('Dataset').astype(int)
  va=~tr
'''+src[src.index('  raw=np.stack'):src.index("  key=''.join")]+'''  parent=Path('residual/enc' if len(key)==1 else 'nested_ft/enc')/key
  if enc=='Cox':
   meta=json.loads((parent/'done.json').read_text())
   assert meta['folds']==key and meta['train']==tr.sum() and meta['events']==self.train.e.sum()
  for layer,n,c in [(3,27,1024)]:
   arr=np.load(parent/'tokens.npy') if enc=='Cox' else np.concatenate([np.load(base/'attention_hpo'/f'part{i}.npy') for i in range(4)])
'''+src[src.index('   assert arr.shape'):]
Path('residual/data.py').write_text(s)
