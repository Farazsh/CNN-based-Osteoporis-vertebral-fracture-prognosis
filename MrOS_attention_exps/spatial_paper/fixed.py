from audit import *
from charts import chart
res=[]
for p in sorted(Path('fixed').glob('*/*_*')):
 name,seed=p.name.split('_')
 cfg=dict(arch=6,seed=int(seed),variant=name,epoch=20,clinical_lr=.03 if name.startswith('Fast') else .01 if name=='Nonlinear' else 'shared')
 (p/'config.json').write_text(json.dumps(cfg))
 for fold in range(4):
  f=p/f'fold{fold}';a=pd.read_csv(f/'epochs.csv');z=np.load(f/'validation.npz')
  assert len(a)==20 and abs(a.val_auc.iloc[-1]-roc_auc_score(z['e'][z['cnn']],z['z'][z['cnn']]))<1e-7
  assert abs(a.val_c.iloc[-1]-concordance_index_censored(z['e'],z['t'],z['z'])[0])<1e-7
  res.append(dict(phase=p.parent.name,architecture=name,configuration=p.name,seed=int(seed),fold=fold,best_epoch=20,epochs=20,development=','.join(str(k) for k in range(4) if k!=fold),checkpoint=str(f/'best.pt'),curves=str(p/'learning_curves.png'),epoch_log=str(f/'epochs.csv'),**a.iloc[-1].drop('epoch').to_dict()))
 if not (p/'learning_curves.png').exists():chart(p)
assert len(res)==168
pd.DataFrame(res).to_csv('fixed.csv',index=False)
