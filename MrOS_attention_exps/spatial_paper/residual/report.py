from pathlib import Path
import numpy as np,pandas as pd
from openpyxl.styles import Font, PatternFill
import openpyxl
import matplotlib
matplotlib.use('Agg')
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
root=Path('residual');out=root/'results'
keys=['encoder','model']
def read(key):return pd.concat([pd.read_csv(out/f'{enc}_{key}.csv') for enc in ['Frozen','Cox']],ignore_index=True)
m=read('metrics')
assert (m.groupby(keys).size()==12).all()
fold=m.groupby(keys+['fold']).mean(numeric_only=True).drop(columns=['seed']).reset_index()
summary=fold.groupby(keys).mean(numeric_only=True).drop(columns=['fold'])
for col in ['auc','C','gap','Cgap']:summary[col+'_SD']=fold.groupby(keys)[col].std()
summary=summary.reset_index().merge(pd.read_csv(root/'descriptions.csv'),how='left')
assert summary.architecture.notna().all()
summary=summary['encoder model architecture train_auc auc auc_SD gap train_c C C_SD Cgap Uno IBS profile_auc_cost query_auc_cost query_C_cost JS_reference gap_SD Cgap_SD profile_C_cost'.split()]
summary=summary.sort_values(['encoder','auc'],ascending=[False,False])
screen=read('screen').groupby(keys+['top']).sum(numeric_only=True).drop(columns='fold').reset_index()
screen['net']=screen.recovered-screen.lost
screen['sensitivity']=100*screen.hits/screen.events
assert (screen.events==92).all()
groups=read('groups').groupby(keys+['group']).sum(numeric_only=True).drop(columns='fold').reset_index()
groups['auc']=groups.concordant/groups.pairs*100
maps=read('maps').groupby(keys)[['agreement','JS']].mean().reset_index()
cal=read('calibration')
cal=cal.groupby(keys+['year','quintile'])[['predicted','KM','AJ']].mean().reset_index()
ci=pd.read_csv(out/'paired.csv')
for r in ci.itertuples():
 vals=summary.set_index(keys)[r.metric]
 assert abs(vals.loc[r.encoder,r.model]-vals.loc[r.reference_encoder,r.reference]-r.delta)<1e-6
audit=pd.read_csv(out/'audit.csv',dtype={'train':str})
sel=pd.read_csv(out/'selection.csv');search=pd.read_csv(out/'search.csv')
pool=sel[sel.model.isin(['B4','C0','C4','C6','C7','C7d','C7q'])]
ss=pool.loc[pool.groupby(['encoder','fold']).inner_auc.idxmax()].merge(fold,on=['encoder','fold','model'])
print(ss.groupby('encoder')[['auc','C','gap']].mean())
readme=(root/'README.txt').read_text().splitlines()
dec=(root/'decisions.md').read_text().splitlines()
sheets={'Summary':summary,'Fold scores':fold,'Paired intervals':ci,'Screening':screen,'Calibration':cal,'Subgroups':groups,'Map stability':maps,'Outer scores':m,'Selection sensitivity':ss,'Selected':sel,'Search':search,'Run index':audit,'Guide':pd.DataFrame({'Definitions':readme}),'Decisions':pd.DataFrame({'Review log':dec})}
with pd.ExcelWriter(out/'Residual_study.xlsx',engine='openpyxl') as w:
 for title,table in sheets.items():
  table.to_csv(out/(title.replace(' ','_')+'.csv'),index=False)
  table.to_excel(w,sheet_name=title,index=False)
  ws=w.sheets[title];ws.freeze_panes='C2' if len(table.columns)>2 else 'A2';ws.auto_filter.ref=ws.dimensions
  for col in ws.columns:
   h=col[0];h.font=Font(color='FFFFFF',bold=True);h.fill=PatternFill('solid',fgColor='15516D')
   ws.column_dimensions[h.column_letter].width=115 if len(table.columns)==1 else max(12,min(78,max(len(str(c.value)) for c in col)+3))
   for cell in col[1:]:
    if len(table.columns)==1:
     cell.alignment=openpyxl.styles.Alignment(wrap_text=True,vertical='center')
     ws.row_dimensions[cell.row].height=17*(1+len(str(cell.value))//95)
    elif isinstance(cell.value,float):cell.number_format='0.000000' if h.value in ['IBS','JS','JS_reference'] else '0.000'
    if len(table.columns)>1 and ws.cell(cell.row,2).value=='C6':cell.fill=PatternFill('solid',fgColor='DDF3EE')
wb=openpyxl.load_workbook(out/'Residual_study.xlsx',read_only=True)
assert all(wb[k].max_row==len(t)+1 for k,t in sheets.items())
with PdfPages(out/'Performance.pdf') as pdf:
 for enc,title in [('Frozen','Pretrained BYOL'),('Cox','Cox fine-tuned BYOL')]:
  s=summary[summary.encoder==enc].set_index('model').loc[['Image','Anchored','Continue','A1','A4','D','B1','B4','C0','C4','C7d','C7q','C7','C6']]
  fig,axes=plt.subplots(1,2,figsize=(12,7),sharey=True)
  for ax,(tr,te,label) in zip(axes,[('train_auc','auc','10-year AUROC (%)'),('train_c','C','Harrell C (%)')]):
   y=np.arange(len(s))
   ax.hlines(y,s[tr],s[te],color='#999999',lw=2)
   ax.scatter(s[tr],y,marker='s',c='#D55E00',label='Training')
   ax.scatter(s[te],y,c='#0072B2',label='Outer fold')
   ax.set_yticks(y,s.index);ax.set_xlabel(label);ax.grid(axis='x',alpha=.25);ax.legend(loc='lower right',ncol=2)
   ax.set_ylim(len(s)+1,-1)
  axes[0].set_yticks(y,[k+'   '+v for k,v in zip(s.index,s.architecture)])
  fig.suptitle(title+'   |   Training and held-out discrimination')
  fig.tight_layout();pdf.savefig(fig);plt.close(fig)
  fig,axs=plt.subplots(2,2,figsize=(11,8))
  for ax,h in zip(axs[0],[5,10]):
   for name,color,symbol in [('Image','#0072B2','o'),('C6','#D55E00','s'),('C7d','#009E73','^')]:
    a=cal[(cal.model==name)&(cal.encoder==enc)&(cal.year==h)&(cal.quintile>0)]
    ax.plot(a.predicted,a.KM,marker=symbol,color=color,label=name)
   lim=max(ax.get_xlim()[1],ax.get_ylim()[1]);ax.plot([0,lim],[0,lim],':',color='grey');ax.set(xlabel='Mean predicted risk (%)',ylabel='Kaplan–Meier risk (%)',title=f'{h} years by risk quintile');ax.legend()
  for ax,col in zip(axs[1],['auc','C']):
   for y,(name,ref) in enumerate([('C6',k) for k in ['Image','Anchored','D','C0','C7d','C7q','C7']]):
    a=ci[(ci.model==name)&(ci.encoder==enc)&(ci.metric==col)&(ci.reference==ref)&(ci.reference_encoder==enc)].iloc[0]
    ax.plot([a.low,a.high],[y,y],color='#0072B2');ax.scatter(a.delta,y,color='#0072B2')
   ax.set_yticks(range(7),['Image','Anchored','D','C0','C7d','C7q','C7']);ax.axvline(0,color='grey',ls=':');ax.set_xlabel('C6 minus comparator, '+col+' (pp), paired 95% interval')
  fig.suptitle(title+'   |   Calibration and paired changes');fig.tight_layout();pdf.savefig(fig);plt.close(fig)
with PdfPages(out/'Learning_curves.pdf') as pdf:
 for (enc,name),a in audit.groupby(keys):
  fig,axs=plt.subplots(1,3,figsize=(12,4))
  for ax,metric in zip(axs,['loss','auc','c']):
   for stage,col,ls in [('train','#0072B2','-'),('val','#D55E00','--')]:
    for f in range(4):
     case=a[a.fold==f]
     win=sel[(sel.encoder==enc)&(sel.model==name)&(sel.fold==f)].iloc[0]
     vals=[pd.read_csv(Path(v)/'epochs.csv')[stage+'_'+metric] for v in case[(case.stage!='outer')&(case.trial==win.trial)].folder]
     curve=pd.concat(vals,axis=1).mean(axis=1)
     ax.plot(curve.index+1,curve,ls,color=col,alpha=.7,label=stage if f==0 else None)
   ax.set(title=metric,xlabel='Epoch');ax.legend()
  fig.suptitle(f'{enc}   {name}   |   Inner fits for selected profile, one line per outer split')
  fig.tight_layout();pdf.savefig(fig);plt.close(fig)
print(len(summary),len(audit))
