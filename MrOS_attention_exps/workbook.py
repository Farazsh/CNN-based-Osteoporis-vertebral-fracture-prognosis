from pathlib import Path
import pandas as pd,numpy as np,json
from openpyxl import load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.worksheet.table import Table,TableStyleInfo
from openpyxl.utils import get_column_letter
from openpyxl.formatting.rule import ColorScaleRule
names=['Clinical linear Cox','Global CT only','Global CT + clinical','Image MIL + clinical','L2 scale (stage 2)','L3 scale (stage 3)','Flat multiscale','Scale attention only','Level attention only','Both attention gates','Both gates + removal']
names[4:6]=['Stage 2 cross-attention','Stage 3 cross-attention']
lookup={f'A{i:02}':s for i,s in enumerate(names,1)}
paths=sorted(p.parent for p in Path('.').glob('*/*/checkpoints.csv'))
def combine(file):return pd.concat([pd.read_csv(p/file) for p in paths],ignore_index=True)
m=combine('checkpoints.csv')
m.insert(2,'description',m.architecture.map(lookup))
m['objective']=(m.val_auc+m.val_c)/2
m['gpu']=m.fold
assert not m.checkpoint.duplicated().any()
assert all(Path(f).exists() for f in m.checkpoint)
sc=combine('robustness.csv')
metrics=['val_auc','val_c','val_ap','uno_c','dynamic_auc','brier10','train_auc','train_c','best_epoch','objective']
def summary(x,keys,metrics):
 z=x.groupby(keys,sort=True)[metrics].agg(['mean','std'])
 z.columns=['_'.join(q) for q in z.columns]
 return z.reset_index()
cols=['phase','architecture','description','configuration','seed']
cfg=summary(m,cols,metrics)
cfg=cfg.merge(m[cols+['lr','wd','dropout','image_dropout','vdrop','dim','heads','weighted','norm','params','curves']].drop_duplicates(),on=cols,validate='1:1')
cfg=cfg.sort_values(['phase','objective_mean'],ascending=[True,False])
key=['phase','architecture','description']
controlled=m[m.phase.isin(['matched','sensitivity'])]
fold=controlled.groupby(key+['fold'])[metrics].mean().reset_index()
r=summary(fold,key,metrics)
s=r[key].copy()
for k in metrics[:-1]:
 scale=1 if k in ['brier10','best_epoch'] else 100
 n=5 if k=='brier10' else 2
 s[k+(' (%)' if scale==100 else '')]=[f'{v*scale:.{n}f} ± {sd*scale:.{n}f}' for v,sd in zip(r[k+'_mean'],r[k+'_std'])]
sc1=sc[sc.phase=='matched'].groupby(['architecture','availability','fold'])[['n','events','binary_n','binary_auc','harrell_c']].mean().reset_index()
rob=summary(sc1,['architecture','availability'],['binary_auc','harrell_c'])
rob=rob.merge(sc1.groupby(['architecture','availability'])[['n','events','binary_n']].sum().reset_index())
for k in ['binary_auc','harrell_c']:
 rob[k+'_drop_pp']=100*(rob.architecture.map(rob[rob.availability=='Pair'].set_index('architecture')[k+'_mean'])-rob[k+'_mean'])
 rob.loc[~rob.availability.isin(['L1 only','L2 only']),k+'_drop_pp']=np.nan
traces=[]
for row in m.itertuples():
 z=pd.read_csv(row.epoch_log)
 z.insert(0,'fold',row.fold);z.insert(0,'configuration',row.configuration);z.insert(0,'phase',row.phase)
 z['selected']=z.epoch==row.best_epoch
 traces.append(z)
e=pd.concat(traces,ignore_index=True)
assert len(e)==m.epochs.sum() and e.selected.sum()==len(m)
e.to_csv('all_epochs.csv',index=False)
m.to_csv('checkpoint_index.csv',index=False)
notes=[
('Scope','Frozen BYOL v8. All results are exploratory. The same outer folds selected epochs and ranked configurations.'),
('Ledger','One row per selected checkpoint. Filter by phase, architecture, seed or fold. File links are relative to this workbook.'),
('Cohorts','Binary AUROC and AP use MrOS-CNN (2549). C, dynamic AUROC and Brier use MrOS-Full (3654, 92 events).'),
('Summary','Three seeds averaged within fold. Mean ± sample SD across four folds. Percentages appear only in marked columns.'),
('Selection','First maximum validation AUROC. Patience 12, 100 epochs. Each epoch is one optimizer update on the full training risk set.'),
('Loss','Objective includes training dropout. Train and validation losses use evaluation mode after the step. Compare trends within set.'),
('Loss levels','Cox loss per event depends on risk set size. Smaller validation risk sets can have a lower loss even with poorer prediction.'),
('Metrics','Val C is Harrell concordance. AP is average precision. Dynamic AUROC and Brier evaluated at day 3652.5. Lower Brier is better.'),
('Search','32 hierarchy trials, seed 42. Selection objective is the mean of validation AUROC and Harrell C. H17 supplied shared settings.'),
('Matched','A01–A11 were retrained with seeds 42, 123 and 2026. A11 seed 42 repeats H17. These runs are not independent replications.'),
('Competitors','Separate seed 42 searches of 16 configurations per leading competitor. Separate from matched comparisons.'),
('Sensitivity','Clinical-only refits at learning rate 0.03 to investigate convergence at the matched training cap. Excluded from main ranking.'),
('Masking','Pair and simulated L1 or L2 only use identical men. Drop is pair score minus masked score in percentage points.'),
('Single level','Natural single has only 10 events among 155 participants. Avoid interpreting its difference from the paired cohort as a masking effect.'),
('Components','A08 learns scale weights. A09 learns vertebra weights. A10 uses both. A11 adds paired-participant vertebra removal in training.'),
('Model inputs','Only applicable parameters affect a given architecture. No clinical tokens for A01–A04. A02 is image only.'),
('Attribution','A11 shuffles each clinical variable with its missing flag across both pathways. Drops are percentage points. No causal inference.'),
('Stability','Total variation between mean attention distributions for each paired man, across seed pairs. Zero indicates identical weights.')]
tab={'Checkpoints':m,'Matched mean SD':s,'Notes':pd.DataFrame(notes,columns=['Topic','Interpretation']),'Matched numeric':r,'Configurations':cfg,'Robustness':rob,'Availability by fold':sc,'Epochs':e}
if Path('analysis/importance.csv').exists():
 for k in ['importance','stability','weights']:tab[k.capitalize()]=pd.read_csv('analysis/'+k+'.csv')
out=Path('MrOS_attention_results.xlsx')
with pd.ExcelWriter('building.xlsx',engine='openpyxl') as w:
 for j,(title,df) in enumerate(tab.items()):
  df.to_excel(w,sheet_name=title,index=False)
  sh=w.sheets[title];sh.freeze_panes='B2' if title=='Notes' else 'D2'
  sh.sheet_view.showGridLines=False
  sh.sheet_properties.pageSetUpPr.fitToPage=True
  sh.sheet_properties.tabColor='007D80' if j in [0,1,5] else '264862'
  tb=Table(displayName='Data'+str(j),ref=sh.dimensions)
  tb.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True)
  sh.add_table(tb)
  for cell in sh[1]:
   k=cell.value
   sh.column_dimensions[cell.column_letter].width=max(16,len(k)+4,32 if k in ['description','configuration','predictor','Topic'] else 0,55 if k in ['checkpoint','curves','epoch_log'] else 0,105 if k=='Interpretation' else 0,24 if title=='Matched mean SD' else 0)
   cell.font=Font(color='FFFFFF',bold=True)
   cell.fill=PatternFill('solid',fgColor='183753')
  for row in sh.iter_rows(min_row=2):
   for c in row:
    k=df.columns[c.column-1]
    if isinstance(c.value,float):c.number_format='0.000000' if k in ['lr','wd','brier10','baseline'] else '0.0000'
    if k in ['checkpoint','curves','epoch_log']:
     c.hyperlink=c.value;c.style='Hyperlink'
    if k=='Interpretation':
     c.alignment=Alignment(wrap_text=True);sh.row_dimensions[c.row].height=32
  sh.row_dimensions[1].height=24
  if title=='Checkpoints':
   for k in ['val_auc','val_c']:
    letter=get_column_letter(df.columns.get_loc(k)+1)
    sh.conditional_formatting.add(f'{letter}2:{letter}{len(df)+1}',ColorScaleRule(start_type='min',start_color='FEF4DE',end_type='max',end_color='84CBC4'))
book=load_workbook('building.xlsx',read_only=True)
assert book['Checkpoints'].max_row==len(m)+1 and book['Epochs'].max_row==len(e)+1
book.close();Path('building.xlsx').replace(out)
print(len(m),len(e));print(s.iloc[:,:5].to_string(index=False))
print(rob[rob.architecture.isin(['A10','A11'])].round(4).to_string(index=False))
print(cfg[cfg.phase=='competitors'].groupby('architecture').head(1).iloc[:,:9])
