from pathlib import Path
import numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
p=Path('analysis')
def read(k):return pd.concat([pd.read_csv(p/f'{k}{i}.csv') for i in range(4)])
a=read('permutations')
assert len(a)==12000 and a.groupby(['predictor','seed','fold']).size().eq(100).all()
f=a.groupby(['predictor','fold'])[['AUROC_drop_pp','C_drop_pp']].mean()
summ=f.groupby('predictor').mean().join(f.groupby('predictor').std().add_suffix('_SD')).sort_values('AUROC_drop_pp',ascending=False)
summ.to_csv(p/'importance.csv');print(summ.round(3))
stab=read('stability');stab.to_csv(p/'stability.csv',index=False)
print(stab.groupby('component').mean(numeric_only=True))
data=[np.load(f) for f in p.glob('maps*.npz')]
assert len(data)==12
def avg(k):return np.average([r[k] for r in data],axis=0,weights=[float(r['n']) for r in data])
names=['Age','BMI','Vertebral SQ grade','Hip fracture','Wrist / forearm fracture','Diabetes','Cardiac disease','Osteoporosis medication','Weekly alcohol','Smoking']
w=pd.DataFrame({'predictor':names,'L1 weight':avg('vertebra')[0],'L2 weight':avg('vertebra')[1],'Stage 2 at L1':avg('scale')[0,:,0],'Stage 3 at L1':avg('scale')[0,:,1],'Stage 2 at L2':avg('scale')[1,:,0],'Stage 3 at L2':avg('scale')[1,:,1],'Query weight':avg('query')})
w.to_csv(p/'weights.csv',index=False)
fig,ax=plt.subplots(1,2,figsize=(12,5.9));fig.subplots_adjust(left=.2,right=.97,top=.81,bottom=.18,wspace=.18)
for j,(k,title) in enumerate([('AUROC_drop_pp','Binary AUROC'),('C_drop_pp','Harrell’s C')]):
 x=ax[j];x.axvline(0,color='#658399',lw=1);x.barh(np.arange(10),summ[k],color=['#0072b2','#cc6318'][j],height=.52)
 for i,name in enumerate(summ.index):
  x.scatter(f.loc[name][k],np.full(4,i),s=16,color='#243645',edgecolors='white',linewidth=.45,zorder=3)
 x.set_yticks(range(10),summ.index if j==0 else ['']*10)
 x.invert_yaxis();x.set_title(title);x.spines[['top','right','left']].set_visible(False);x.set_xlabel('Drop after permutation (percentage points)')
fig.text(.04,.918,'A11   /   Clinical permutation importance',size=18,weight='bold',color='#173752')
fig.text(.04,.038,'Bars show four-fold means. Dots show individual folds averaged over three seeds and 100 permutations per seed.',size=11)
fig.savefig(p/'importance.png',dpi=150);plt.close(fig)
fig,ax=plt.subplots(2,3,figsize=(11,6.6));fig.subplots_adjust(left=.06,right=.92,bottom=.13,top=.8,hspace=.22,wspace=.13)
for i,n in enumerate([6,3]):
 maps=avg(f'spatial{i+2}').mean(1).reshape(2,n,n,n).sum(1)*n*n
 for j in range(2):
  im=ax[j,i].imshow(maps[j],cmap='viridis',vmin=0,vmax=maps.max(),interpolation='nearest')
  ax[j,i].set_xticks([]);ax[j,i].set_yticks([])
  if i==0:ax[j,i].set_ylabel('L'+str(j+1),weight='bold')
 ax[0,i].set_title(f'Stage {i+2}  /  {n} × {n} projection')
 fig.colorbar(im,ax=ax[:,i],fraction=.045,pad=.03)
for i in [0,1]:
 x=ax[i,2]
 vals=avg('scale')[i].mean(0)
 x.bar(['Stage 2','Stage 3'],vals,color=['#0072B2','#D55E00'])
 x.set_ylim(0,1);x.spines[['top','right']].set_visible(False)
 x.set_title(f'L{i+1} weight = {avg("vertebra")[i].mean():.1%}')
 for k,v in enumerate(vals):x.text(k,v+.03,f'{v:.1%}',ha='center')
fig.text(.05,.926,'A11   /   Spatial and scale attention for paired vertebrae',weight='bold',size=17,color='#173752')
fig.text(.05,.875,'Mean over paired participants, seeds, heads and clinical queries. Color scales are multiples of uniform attention.',size=10)
fig.text(.05,.035,'Summed along the first grid axis. Grid coordinates are not anatomical landmarks. Weights do not establish clinical importance.',size=10)
fig.savefig(p/'attention.png',dpi=150)
