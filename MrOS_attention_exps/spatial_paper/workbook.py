from pathlib import Path
import pandas as pd,numpy as np
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.table import Table,TableStyleInfo
read=lambda n:pd.read_csv(n+'.csv')
main=pd.concat(pd.read_csv(p).assign(stage=p.parts[0]) for p in Path('.').glob('*/*/*_*/checkpoints.csv'))
fixed=read('fixed').assign(stage='fixed')
intc=read('internal').rename(columns={'model':'architecture','epoch':'best_epoch'})
intc['curves']=intc.checkpoint.map(lambda f:str(Path(f).parent.parent/'learning_curves.png'))
intc['fold']=intc.inner.fillna(intc.outer).astype(int);intc['phase']='Frozen'
ck=pd.concat([main,fixed,intc],ignore_index=True)
assert len(ck)==1008 and ck.checkpoint.is_unique and all(Path(f).exists() for f in ck.checkpoint)
ck=ck.rename(columns=dict(phase='encoder',best_epoch='selected_epoch',fold='evaluated_fold'))
cols='stage encoder architecture seed development evaluated_fold outer inner selected_epoch epochs val_auc val_c checkpoint epoch_log curves'.split()
ck=ck[cols+[c for c in ck if c not in cols]]
ck.to_csv('checkpoints.csv',index=False)
fold=read('folds')
summary=fold.groupby('model').agg(auc=('auc','mean'),auc_sd=('auc','std'),harrell_c=('harrell_c','mean'),c_sd=('harrell_c','std')).reset_index()
summary['protocol']=summary.model.map(lambda x:'Inner epoch selection' if ' Inner ' in x else 'Fixed 20' if 'Fixed' in x else 'Historical' if x.split()[0] not in ['Cox','Frozen'] else 'Outer early stopping')
summary['type']=summary.model.map(lambda x:'Perturbation' if ' CT ' in x else 'Decomposition' if 'Additive' in x else 'Prediction')
summary=summary.sort_values(['type','protocol','auc'],ascending=[False,False,False])
summary.to_csv('summary.csv',index=False)
def grouped(p,keys,metrics):return read(p).groupby(keys.split())[metrics.split()].mean().reset_index()
scenarios=pd.concat(pd.read_csv(p) for p in Path('.').glob('*/*/*_*/robustness.csv'))
tabs={'Guide':pd.DataFrame([x.split('|',1) for x in Path('guide.txt').read_text().splitlines()],columns=['Topic','Interpretation']),'Performance':summary,'Paired differences':read('paired'),'By fold':fold,'Calibration':read('calibration'),'Horizon means':grouped('horizons','encoder model year','dynamic_auc brier IBS_1_10 predicted'),'Interaction':read('diagnostics'),'Spatial tests':grouped('spatial','encoder test','auc c mean_abs_score_change js_nats'),'Stability':read('stability'),'Importance':grouped('importance','encoder variable','AUROC_drop_pp C_drop_pp'),'Effects':read('effects'),'Subgroups':read('subgroups'),'Vertebra masks':scenarios,'Horizon detail':read('horizons'),'Checkpoints':ck,'Decisions':pd.DataFrame({'Stage and decision':Path('decisions.txt').read_text().splitlines()})}
wb=Workbook();wb.remove(wb.active)
for j,(name,df) in enumerate(tabs.items()):
 ws=wb.create_sheet(name);ws.freeze_panes='B2';ws.sheet_view.showGridLines=False
 ws.append(list(df.columns))
 for row in df.itertuples(index=False,name=None):ws.append([None if pd.isna(x) else x for x in row])
 for k,c in enumerate(df,1):
  width=min(68,max(len(c)+4,16,min(df[c].astype(str).str.len().max()+3,32 if df[c].dtype!='object' else 68)))
  if name in ['Guide','Decisions']:width=108 if k==len(df.columns) else 32
  ws.column_dimensions[get_column_letter(k)].width=width
  if df[c].dtype.kind=='f':
   for col in ws.iter_cols(min_col=k,max_col=k,min_row=2):
    for cell in col:cell.number_format='0.0000'
 if name in ['Guide','Decisions']:
  for row in ws.iter_rows(min_row=2):
   ws.row_dimensions[row[0].row].height=51
   for cell in row:cell.alignment=Alignment(wrap_text=True,vertical='center')
 tab=Table(displayName='Results'+str(j),ref=ws.dimensions);tab.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True)
 ws.add_table(tab);ws.row_dimensions[1].height=24
wb.save('Spatial_MrOS.xlsx')
assert load_workbook('Spatial_MrOS.xlsx',read_only=True)['Checkpoints'].max_row==1009
print([(k,len(v)) for k,v in tabs.items()])
