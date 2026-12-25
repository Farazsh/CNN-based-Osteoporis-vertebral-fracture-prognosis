"""Two independent TPE studies. Launch using run_cox_encoders.sh."""
from pathlib import Path
import json,time,subprocess,os
from concurrent.futures import ThreadPoolExecutor,as_completed
from openpyxl import load_workbook
from openpyxl.styles import Font,PatternFill
import optuna,pandas as pd,numpy as np
from cox_encoder_metrics import evaluate
root=Path('survival_outputs/cox_encoder')
methods=['partial','full']
studies={k:optuna.create_study(direction='maximize',sampler=optuna.samplers.TPESampler(seed=42,n_startup_trials=8)) for k in methods}
history=[];folds=[];curves=[]
metrics=['harrell_c','binary_auc','uno_c','dynamic_auc','average_precision','brier10','train_harrell_c','selected_epoch']
def suggest(t,mode):
 partial=mode=='partial'
 return dict(first=t.suggest_categorical('first',[2,3,4]) if partial else 0,
             lr=t.suggest_float('lr',1e-6,1e-4 if partial else 1e-5,log=True),
             head_lr=t.suggest_float('head_lr',1e-4,1e-3,log=True),
             decay=t.suggest_categorical('decay',[.6,.8,1.] if partial else [.6,.8]),
             dropout=t.suggest_float('dropout',.1,.5),wd=t.suggest_float('wd',.001,.1,log=True),
             pool=t.suggest_categorical('pool',['mean','max']))
def write(status):
 notes=[status,time.ctime(),'Exploratory outer validation. Same folds select epochs and rank candidates. No independent test estimate.',
 'Image only. Frozen BYOL initialization, then partial or full Cox updates. No clinical fusion here.',
 'First trainable stage 0 includes stem. First 2/3/4 updates that stage through stage 4. BN running statistics fixed.',
 '20 TPE candidates per method, including reference 00. AdamW. Seed 42. LR is stage 4 rate. Earlier stages multiply by decay per stage.',
 'Efron loss, one full-risk-set step per epoch. Validation Harrell C patience 5 and 30 epoch cap. Earliest tie wins.',
 'L1/L2 channel-wise mean or max before dropout and linear Cox head. No synthetic examples or augmentation.',
 'Mean ± sample SD across four validation folds. Percentage points except raw Brier score and epochs. Numeric scores are fractions.',
 'MrOS-Full 3654 participants and 92 events. Binary AUROC and average precision use the 2549 MrOS-CNN participants.',
 'Ten-year horizon 3653 days. Time-dependent and Brier estimates at 3652.5 days. Lower Brier is better.',
 'See per-candidate directories for best model weights, training curves and predictions. Trial IDs are zero-based.']
 tables={'Readme':pd.DataFrame({'Study details':notes})}
 if history:
  nums=pd.DataFrame(history).sort_values(['method','harrell_c'],ascending=[True,False])
  compact=nums[['candidate','method','first','pool','lr','head_lr','decay','wd','dropout']].copy()
  for k in metrics:
   scale=1 if k in ['brier10','selected_epoch'] else 100
   n=5 if k=='brier10' else 2
   compact[k+(' (%)' if scale==100 else '')]=[f'{x*scale:.{n}f} ± {y*scale:.{n}f}' for x,y in zip(nums[k],nums[k+'_sd'])]
  tables={'Mean and SD':compact,**tables,'Numeric scores':nums,'Four folds':pd.concat(folds),'Epochs':pd.concat(curves)}
  nums.to_csv(root/'ranking.csv',index=False)
 tmp=root/'summary.tmp.xlsx'
 with pd.ExcelWriter(tmp,engine='openpyxl') as w:
  for title,tab in tables.items():
   tab.to_excel(w,sheet_name=title,index=False)
   s=w.sheets[title];s.freeze_panes='C2' if title!='Readme' else 'A2'
   if title!='Readme':s.auto_filter.ref=s.dimensions
   for c in s[1]:
    c.font=Font(color='FFFFFF',bold=True);c.fill=PatternFill('solid',fgColor='183650')
    s.column_dimensions[c.column_letter].width=150 if title=='Readme' else 38 if c.value=='role' else max(21,len(c.value)+4)
   for row in s.iter_rows(min_row=2):
    for c in row:
     if isinstance(c.value,float):c.number_format='0.00000000'
   if title=='Mean and SD':
    for i in compact.groupby('method',sort=False).head(1).index:
     for c in s[compact.index.get_loc(i)+2]:c.fill=PatternFill('solid',fgColor='CCEEE0')
 book=load_workbook(tmp,read_only=True)
 if history:assert book['Mean and SD'].max_row==len(history)+1 and book['Four folds'].max_row==4*len(history)+1
 book.close()
 tmp.replace(root/'Cox_encoder_HPO.xlsx')
 (root/'status.txt').write_text(status+' '+time.ctime()+'\n')
def complete(p,i):
 log=p/f'gpu{i}.log'
 return log.exists() and f'complete {i} ' in log.read_text() and all((p/f).exists() for f in [f'fold{i}.pt',f'fold{i}.csv',f'curve{i}.csv',f'traincheck{i}.npz'])
def fit(p,i):
 if complete(p,i):return
 log=p/f'gpu{i}.log'
 for attempt in range(3):
  env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i),COX_BATCH=str(64//2**attempt))
  if log.exists():log.replace(p/f'gpu{i}.old{attempt}')
  with log.open('w') as stream:
   try:
    proc=subprocess.run([env['TORCH_PY'],'-u','cox_encoder_fold.py',str(p),str(i)],stdout=stream,stderr=subprocess.STDOUT,env=env,timeout=1400)
   except subprocess.TimeoutExpired:continue
  if proc.returncode==0 and complete(p,i):return
  print(time.ctime(),'retry',p,i,flush=True)
  time.sleep(8)
 raise RuntimeError(f'Check {log}')
def trial(mode,n):
 name=f'{mode}{n:02d}'
 p=root/name;p.mkdir(exist_ok=True)
 conf=p/'config.json'
 study=studies[mode]
 if conf.exists():study.enqueue_trial(json.loads(conf.read_text()))
 t=study.ask();cfg=suggest(t,mode)
 if conf.exists():assert cfg==json.loads(conf.read_text())
 else:conf.write_text(json.dumps(cfg))
 print(time.ctime(),name,cfg,flush=True)
 return name,p,t,cfg
def record(mode,desc):
 name,p,t,cfg=desc
 m=evaluate(p)
 studies[mode].tell(t,float(m.harrell_c.mean()))
 row=dict(candidate=name,method=mode,**cfg)
 for k in metrics:row[k]=m[k].mean();row[k+'_sd']=m[k].std()
 history.append(row)
 folds.append(m.assign(candidate=name))
 for i in range(4):curves.append(pd.read_csv(p/f'curve{i}.csv').assign(candidate=name,fold=i))
 print(time.ctime(),'saved',name,row['harrell_c'],row['binary_auc'],flush=True)
 write(f'{len(history)}/40 candidates scored')
if __name__=='__main__':
 if not (root/'Cox_encoder_HPO.xlsx').exists():write('Running reference candidates')
 for n in range(20):
  descs={m:trial(m,n) for m in methods}
  # One queue per physical GPU. Use its free time while another fold finishes.
  with ThreadPoolExecutor(max_workers=4) as executor:
   def queue(i):
    for key in methods:fit(descs[key][1],i)
   jobs=[executor.submit(queue,i) for i in range(4)]
   while not all(job.done() for job in jobs):
    if all(complete(descs['partial'][1],i) for i in range(4)) and len(history)==2*n:record('partial',descs['partial'])
    time.sleep(3)
   for job in jobs:job.result()
  if len(history)==2*n:record('partial',descs['partial'])
  record('full',descs['full'])
 write('Completed 40 candidates and 160 fold fits')
 (root/'DONE').write_text(time.ctime())
