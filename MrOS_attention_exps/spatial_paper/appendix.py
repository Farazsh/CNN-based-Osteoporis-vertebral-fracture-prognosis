from charts import *
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
with PdfPages('Spatial_views.pdf') as pdf:
 index=pd.read_csv('../../survival_outputs/extracted_features/metadata.csv')
 ct=np.load('../../survival_outputs/cox_encoder/patches.npy',mmap_mode='r')
 for fold in range(4):
  d=np.load(f'pilot/Frozen/Free_42/fold{fold}/validation.npz')
  for eligible in [d['levels'].all(1),~d['levels'].all(1)]:
   i=np.flatnonzero(eligible)[0];level=d['levels'][i].argmax()
   j=index.index[(index.SubjectID==d['ids'][i])&(index.Vertebra==f'L{level+1}')][0]
   m=[np.load(f'inner_maps/Frozen/{fold}_{s}.npz') for s in [42,123,2026]]
   a,b=[np.mean([z[key][i].reshape(2,3,3,3)[level] for z in m],0) for key in ['map70','map80']]
   fig,axes=plt.subplots(4,4,figsize=(11,11))
   fig.subplots_adjust(left=.1,right=.95,top=.88,bottom=.1,wspace=.02,hspace=.08)
   fig.suptitle(f'Fold {fold}    /    L{level+1}    /    '+('Paired vertebrae' if d['levels'][i].all() else 'Single vertebra'),fontsize=18)
   for k in range(4):
    axes[0,k].set_title(['CT','Age 70','Age 80','Change, 80 minus 70'][k])
    for h in range(4):
     ax=axes[h,k];ax.set_xticks([]);ax.set_yticks([])
     if k==0:ax.set_ylabel('3D grid' if h==3 else f'Slice {8+15*h}')
     if h==3:
      if k==0:
       ax.axis('off');ax.text(.05,.4,'3D token grid\nMarker area reflects\nabsolute weight\nor change.',fontsize=11);continue
      ax.remove();ax=fig.add_subplot(4,4,13+k,projection='3d')
      v=[a,b,b-a][k-1].ravel();xyz=np.indices((3,3,3)).reshape(3,-1)
      vmax=max(a.max(),b.max()) if k!=3 else np.abs(b-a).max()
      ax.scatter(*xyz,c=v,s=12+300*abs(v)/vmax,cmap='magma' if k!=3 else 'RdBu_r',vmin=0 if k!=3 else -vmax,vmax=vmax)
      ax.set(xticks=[0,1,2],yticks=[0,1,2],zticks=[0,1,2]);continue
     ax.imshow(ct[j,0,:,:,8+15*h].T,cmap='gray',origin='lower')
     if k:
      vmax=max(a.max(),b.max()) if k!=3 else np.abs(b-a).max()
      ax.imshow([a,b,b-a][k-1][:,:,h].T,extent=(-.5,46.5,-.5,46.5),cmap='magma' if k!=3 else 'RdBu_r',vmin=0 if k!=3 else -vmax,vmax=vmax,alpha=.62,origin='lower')
   fig.text(.09,.04,'First eligible case in file order. Fixed CT, hypothetical ages. Weight colors share a within-case scale.\nChange uses its own symmetric scale. Red indicates an increase. Grid alignment is approximate.',fontsize=11)
   pdf.savefig(fig);plt.close(fig)
for p in sorted(Path('internal').glob('outer*/*_*')):
 fig,axes=plt.subplots(4,2,figsize=(10,9),layout='constrained')
 fig.suptitle(f'{p.parent.name}   /   {p.name}      Frozen BYOL')
 for row,f in zip(axes,sorted(x for x in p.iterdir() if x.is_dir())):
  a=pd.read_csv(f/'epochs.csv');j=json.loads((f/'summary.json').read_text())['epoch']
  for ax,k in zip(row,['loss','auc']):
   ax.plot(a.epoch,a['train_'+k],c='#0072B2',label='Training')
   ax.plot(a.epoch,a['val_'+k],c='#BF5300',marker='o' if f.name=='refit' else None,label='Outer evaluation' if f.name=='refit' else 'Inner validation')
   ax.axvline(j,ls=':',c='gray');ax.set_ylabel(f.name+' '+k);ax.legend(fontsize=8);ax.set_xlabel('Epoch')
 fig.savefig(p/'learning_curves.png',dpi=105);plt.close(fig)
