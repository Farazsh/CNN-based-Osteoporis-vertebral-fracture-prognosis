"""Outer validation pilot. Run via bash run_attention_hpo.sh."""
import json,os,subprocess,time,sys
from pathlib import Path
import optuna, pandas as pd, numpy as np
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from hpo_metrics import evaluate
D=Path('survival_outputs/attention_hpo')
started=float((D/'started').read_text())
study=optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=10))
records=[]; folds=[]; curves=[]
def params(t):
 return dict(layer=t.suggest_categorical('layer',[2,3]),dim=t.suggest_categorical('dim',[4,8,16]),
  lr=t.suggest_float('lr',.0002,.005,log=True),wd=t.suggest_float('wd',.001,.2,log=True),
  dropout=t.suggest_float('dropout',.1,.5),image_dropout=t.suggest_float('image_dropout',0,.3),
  norm=t.suggest_categorical('norm',[False,True]),weighted=t.suggest_categorical('weighted',[False,True]))
def export(status):
 tab=pd.DataFrame(records).sort_values('objective',ascending=False)
 design=['Exploratory outer validation only. Same folds used for selection and scoring.',
 'Four folds on GPU 0–3. No inner loop. Best binary AUROC, patience 12, 100 epochs maximum.',
 'Objective = average of mean binary AUROC and mean Harrell C. Higher is better.',
 'Binary metrics on 2549 MrOS-CNN participants. Survival metrics on 3654 MrOS-Full participants.',
 'Fraction scale. Sample SD across four folds. Seed 42 for search. Additional seeds check stability only.',
 'Frozen BYOL, separate clinical queries, single head, Efron Cox, full risk sets, AdamW.',
 'weighted = learned aggregation over clinical queries. norm = image LayerNorm. wd = weight decay.',
 'The reference has the initial pilot settings with updated patience. No independent test set.']
 out=D/'progress.tmp.xlsx'
 with pd.ExcelWriter(out,engine='openpyxl') as w:
  pd.DataFrame({'Run status and interpretation':[status,time.ctime(),*design]}).to_excel(w,sheet_name='Readme',index=False)
  tab[tab.seed==42].to_excel(w,sheet_name='Ranked search',index=False)
  tab[tab.seed!=42].to_excel(w,sheet_name='Additional seeds',index=False)
  tab.groupby('config').agg(seeds=('seed','size'),mean_auc=('binary_auc','mean'),mean_c=('harrell_c','mean'),mean_score=('objective','mean'),seed_sd=('objective','std')).reset_index().to_excel(w,sheet_name='Seed stability',index=False)
  pd.concat(folds).to_excel(w,sheet_name='Fold metrics',index=False)
  pd.concat(curves).to_excel(w,sheet_name='Learning curves',index=False)
  for s in w.book:
   s.freeze_panes='B2'
   if s.title!='Readme':s.auto_filter.ref=s.dimensions
   for cell in s[1]:
    cell.font=Font(color='FFFFFF',bold=True)
    cell.fill=PatternFill('solid',fgColor='164967')
    s.column_dimensions[cell.column_letter].width=125 if s.title=='Readme' else max(16,len(cell.value)+4)
   for row in s.iter_rows(min_row=2):
    for cell in row:
     if isinstance(cell.value,float):cell.number_format='0.000000'
 book=load_workbook(out,read_only=True)
 assert book['Fold metrics'].max_row==len(records)*4+1
 book.close()
 out.replace(D/'results.xlsx')
 tab.to_csv(D/'ranking.csv',index=False)
 (D/'status.txt').write_text(status+' '+time.ctime()+'\n'+str(len(records))+' four-fold runs saved\n')
def run(name,cid,cfg):
 path=D/name
 path.mkdir(exist_ok=True)
 conf=path/'config.json'
 if conf.exists():assert cfg==json.loads(conf.read_text())
 else:conf.write_text(json.dumps(cfg))
 print(time.ctime(),name,cfg,flush=True)
 for attempt in range(3):
  jobs=[]
  for i in range(4):
   log=path/f'gpu{i}.log'
   if log.exists() and 'complete '+str(i)+' ' in log.read_text() and all((path/f'fold{i}.{ext}').exists() for ext in ['pt','csv']):continue
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i))
   with log.open('w') as f:
    jobs.append(subprocess.Popen([os.environ['TORCH_PY'],'hpo_fold.py',str(i),str(path)],stdout=f,stderr=subprocess.STDOUT,env=env))
  until=time.time()+540
  for job in jobs:
   try:job.wait(timeout=max(1,until-time.time()))
   except subprocess.TimeoutExpired:job.kill();job.wait()
  if all(j.returncode==0 for j in jobs):break
  print('Retrying failed folds',name,attempt,flush=True)
  time.sleep(20)
 else:raise RuntimeError('GPU failure '+name)
 m=evaluate(path)
 folds.append(m.assign(run=name,config=cid,seed=cfg['seed']))
 for i in range(4):curves.append(pd.read_csv(path/f'curve{i}.csv').assign(run=name,fold=i))
 score=float((m.binary_auc.mean()+m.harrell_c.mean())/2)
 r=dict(run=name,config=cid,objective=score,**cfg)
 for k in ['binary_auc','harrell_c','uno_c','dynamic_auc','average_precision','brier10','train_harrell_c','selected_epoch']:
  r[k]=m[k].mean(); r[k+'_sd']=m[k].std()
 records.append(r)
 print(name,'objective',score,flush=True)
 return score
def main():
 for i in range(24):
  name=f't{i:03}'
  conf=D/name/'config.json'
  if conf.exists():
   fixed=json.loads(conf.read_text());fixed.pop('seed')
   study.enqueue_trial(fixed)
  elif time.time()-started>7*3600:return 'Time budget reached'
  trial=study.ask()
  cfg=params(trial)
  score=run(name,name,dict(cfg,seed=42))
  study.tell(trial,score)
  export('Search in progress')
 top=sorted(records,key=lambda x:-x['objective'])[:3]
 for seed in [123,2026]:
  for r in top:
   cid=r['config']; name=f'{cid}_s{seed}'
   if time.time()-started>7*3600 and not (D/name).exists():return 'Time budget reached'
   cfg=json.loads((D/cid/'config.json').read_text())
   cfg['seed']=seed
   run(name,cid,cfg)
   export('Seed checks in progress')
 return 'Completed'
status=main()
export(status)
(D/'DONE').write_text(status+' '+time.ctime())
