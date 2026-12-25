"""One learning-curve dashboard with four fold-specific pairs per run."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import json,time
import pandas as pd
def chart(p):
 cfg=json.loads((p/'config.json').read_text())
 fig,axs=plt.subplots(4,2,figsize=(12,10))
 fig.subplots_adjust(left=.095,right=.975,hspace=.46,wspace=.16,bottom=.07,top=.855)
 fig.text(.045,.952,f'{p.parent.name}   /   {p.name}      A{cfg["arch"]:02d}   •   seed {cfg["seed"]}',fontsize=18,weight='bold',color='#173752')
 fig.text(.045,.915,'Selected epoch marked by a vertical line and dot. Each update uses the complete training risk set.',fontsize=11,color='#425e73')
 for i,row in enumerate(axs):
  f=p/f'fold{i}'
  a=pd.read_csv(f/'epochs.csv')
  j=int(a.val_auc.idxmax())
  assert j+1==json.loads((f/'metrics.json').read_text())['best_epoch']
  for col,k in enumerate(['loss','auc']):
   ax=row[col]
   for tag,lab,color,style in [('train','Training','#0072B2','-'),('val','Validation','#D55E00','--')]:
    ax.plot(a.epoch,a[tag+'_'+k],style,lw=1.8,color=color,label=lab)
   ax.axvline(j+1,c='#65798B',lw=1,ls=':')
   ax.scatter(j+1,a['val_'+k][j],s=32,color='#D55E00',zorder=4)
   ax.grid(axis='y',alpha=.21)
   ax.spines[['top','right']].set_visible(False)
   ax.xaxis.set_major_locator(MaxNLocator(nbins=7,integer=True))
   ax.tick_params(labelsize=9)
   if col==0:ax.set_ylabel(f'Fold {i}',weight='bold',color='#173752')
   else:ax.set_ylim(min(.45,a.val_auc.min()-.03,a.train_auc.min()-.03),1)
   if i==0:ax.set_title(['Efron Cox loss per event','Binary AUROC'][col],loc='left',weight='bold',color='#173752')
   if i==3:ax.set_xlabel('Epoch')
  row[1].text(.99,.06,f'Best epoch {j+1}    AUROC {a.val_auc[j]:.3f}',transform=row[1].transAxes,ha='right',fontsize=9,bbox=dict(facecolor='white',alpha=.88,edgecolor='none'))
 fig.legend(*axs[0,0].get_legend_handles_labels(),loc='upper right',bbox_to_anchor=(.98,.978),ncol=2,frameon=False)
 fig.savefig(p/'temp.png',dpi=135);plt.close(fig);(p/'temp.png').replace(p/'learning_curves.png')
if __name__=='__main__':
 while True:
  pending=[p.parent for p in Path('.').glob('*/*/result.json') if not (p.parent/'learning_curves.png').exists()]
  for p in pending:chart(p);print(p,flush=True)
  if Path('TRAINED.txt').exists() and len(list(Path('.').glob('*/*/learning_curves.png')))==97:break
  time.sleep(2)
