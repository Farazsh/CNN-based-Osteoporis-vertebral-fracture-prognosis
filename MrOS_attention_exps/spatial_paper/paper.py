import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from pathlib import Path
import numpy as np,pandas as pd,textwrap
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
ink='#13324A';blue='#0072B2';orange='#BF5300';green='#007961';violet='#845696'
pdf=PdfPages('Study_review.pdf')
def page(num,section,title):
 global fig
 fig=plt.figure(figsize=(12,8.5))
 fig.text(.055,.939,'MrOS     /     VERTEBRAL FRACTURE PROGNOSIS                                 '+section.upper(),color=green,weight='bold')
 fig.text(.055,.867,title,fontsize=23,weight='bold',color=ink)
 fig.text(.055,.036,'DEVELOPMENT COHORT     /     3,654 MEN     /     92 EVENTS     /     NO INDEPENDENT TEST',color=ink,fontsize=9)
 fig.text(.91,.036,f'{num:02d} / 05',color=ink,fontsize=9)
def note(y,s):
 fig.text(.055,y,textwrap.fill(s,119),va='top',fontsize=12,linespacing=1.38,color=ink)
def save():
 pdf.savefig(fig);plt.close(fig)
s=pd.read_csv('summary.csv').set_index('model')
page(1,'Evidence assessment','Clinical conditioning did not reliably improve prediction')
note(.815,'When the evaluated fold no longer selected the stopping epoch, the proposed interaction model fell behind image-only attention. The strongest evidence favors a study of evaluation bias and spatial reliability.')
ax=fig.add_axes([.055,.365,.89,.34]);ax.axis('off')
rows=[]
for n,k in [('Image-only MIL','Image'),('Image MIL + clinical score','MIL'),('Standard cross-attention','Standard'),('Proposed anchored attention','Free'),('Image-only MIL, two heads','TwoImage'),('Standard attention, two heads','TwoStandard'),('Anchored attention, two heads','Heads')]:
 r=s.loc['Frozen Inner '+k];rows.append([n,f'{100*r.auc:.2f} ± {100*r.auc_sd:.2f}',f'{100*r.harrell_c:.2f} ± {100*r.c_sd:.2f}'])
tb=ax.table(cellText=rows,colLabels=['Frozen BYOL with inner stopping','10-year AUROC (%)','Harrell C (%)'],cellLoc='left',colLoc='left',colWidths=[.49,.27,.24],bbox=[0,0,1,1])
tb.auto_set_font_size(False);tb.set_fontsize(12)
for (i,j),c in tb.get_celld().items():
 c.set_edgecolor('white');c.set_facecolor(ink if i==0 else '#D8EFEA' if i==4 else '#EFF4F6' if i%2 else '#F9FBFC');c.get_text().set_color('white' if not i else ink)
note(.32,'Three seeds were averaged within each fold. Values show the four-fold mean ± sample SD. Binary AUROC uses 2,549 men with known binary outcomes. Harrell C uses all 3,654 men. Baseline fracture history and follow-up are participant-level.')
note(.195,'The anchored model minus image-only MIL yielded −0.35 AUROC points (95% interval −1.76 to +1.04) and −0.83 C points (−2.32 to +0.59). These results also leave room for a small benefit. They do not establish equivalence.')
save()
page(2,'Selection sensitivity','The apparent advantage depends on stopping policy')
p=pd.read_csv('paired.csv');p=p[p.metric=='AUROC'].set_index(['reference','comparator'])
ax=fig.add_axes([.335,.43,.58,.34])
for i,(k,l) in enumerate([('Frozen','Frozen · outer stopping'),('Cox','Cox · outer stopping'),('Frozen Fixed','Frozen · fixed 20'),('Cox Fixed','Cox · fixed 20'),('Frozen Inner','Frozen · inner stopping')]):
 r=p.loc[(k+' Free',k+' Image')];ax.errorbar(r.gain_pp,4-i,xerr=[[r.gain_pp-r.lower],[r.upper-r.gain_pp]],fmt='o',ms=8,capsize=4,color=[blue,blue,orange,orange,green][i])
ax.set_yticks(range(4,-1,-1),['Frozen · outer stopping','Cox · outer stopping','Frozen · fixed 20','Cox · fixed 20','Frozen · inner stopping'])
ax.axvline(0,color=ink,ls='--');ax.set_ylim(-.6,4.6);ax.set_xlabel('Anchored minus image-only MIL, AUROC percentage points')
note(.318,'Outer stopping maximizes the reported fold’s AUROC. Fixed 20 removes that specific choice but was informed by the pilot. Inner stopping uses median best duration across three training-only splits, then refits on all three development folds.')
note(.192,'The 2,000 paired participant bootstrap draws preserve folds, events and binary eligibility. Intervals condition on predictions. They omit retraining and search uncertainty. The Cox checkpoints used outer C for selection, so only frozen BYOL was used for the inner analysis.')
save()
page(3,'Mechanism','The attention maps move, but localization is unstable')
note(.815,'The same CT is shown under two synthetic age profiles. These are model sensitivity tests. The 3 × 3 × 3 tokens have overlapping receptive fields and cannot resolve individual anatomical compartments.')
z=np.load('pilot/Frozen/Free_42/fold0/validation.npz')
a=[np.load(f'inner_maps/Frozen/0_{seed}.npz') for seed in [42,123,2026]]
y=[np.mean([m[k] for m in a],axis=0).reshape(-1,2,3,3,3) for k in ['map70','map80']]
idx=np.flatnonzero(z['levels'].all(1))[0]
meta=pd.read_csv('../../survival_outputs/extracted_features/metadata.csv')
j=meta.index[(meta.SubjectID==z['ids'][idx])&(meta.Vertebra=='L1')][0]
ct=np.load('../../survival_outputs/cox_encoder/patches.npy',mmap_mode='r')[j,0]
v=max(x[idx,0].max() for x in y)
for i in range(3):
 ax=fig.add_axes([.07+.30*i,.44,.255,.255]);ax.axis('off')
 ax.imshow(ct[:,:,23].T,cmap='gray',origin='lower')
 if i:ax.imshow(y[i-1][idx,0,:,:,1].T,extent=(-.5,46.5,-.5,46.5),origin='lower',alpha=.59,cmap='inferno',vmin=0,vmax=v)
 ax.set_title(['L1 · central slice','Age set to 70','Age set to 80'][i],color=ink)
fig.text(.08,.395,'First paired case in fold 0. Seed-mean maps use one shared intensity scale. Light cells have higher attention.',fontsize=10,color=ink)
note(.342,'With inner selection, the highest-weight token agreed across seeds only 18% of the time. Replacing the top three tokens cost 0.92 AUROC points versus 0.06 for random tokens. This tests reliance on learned features.')
note(.216,'On the original CT, top-region masking cost just 0.15 points more than random masking (−0.39 to +0.71). Masks derived from swapped clinical profiles hurt more than true-profile masks. The evidence does not support patient-specific anatomical localization.')
save()
page(4,'Clinical performance','Mortality changes the interpretation of fracture risk')
cal=pd.read_csv('calibration.csv');km=pd.read_csv('KM.csv')
ax=fig.add_axes([.085,.46,.36,.31]);b=fig.add_axes([.575,.46,.36,.31])
for yr,col,mark in [(5,blue,'o'),(10,orange,'s')]:
 r=cal[(cal.encoder=='Frozen Inner')&(cal.year==yr)&(cal.quartile!='All')]
 ax.plot(100*r.predicted,100*r.KM_risk,marker=mark,color=col,label=f'{yr} y KM')
 ax.plot(100*r.predicted,100*r.AJ_risk,marker=mark,color=col,ls='--',mfc='white',label=f'{yr} y AJ')
ax.plot([0,10],[0,10],':',color=ink);ax.legend(fontsize=9);ax.set(xlabel='Mean net risk (%)',ylabel='Observed risk (%)',title='Risk quartiles')
for i,col,ls in zip(range(1,5),[blue,green,violet,orange],['-','--',':','-.']):
 r=km[(km.encoder=='Frozen Inner')&(km.quartile==str(i))]
 b.step(r.day/365.25,r.survival*100,where='post',color=col,ls=ls,label=f'Q{i}')
b.set(xlabel='Follow-up (years)',ylabel='Fracture-free survival (%)',title='Kaplan–Meier by 10-year score');b.legend(fontsize=9,ncol=2)
note(.34,'Inner-selected anchored attention reached time-dependent AUROC 82.79% at five years and 81.43% at ten. The ten-year top quartile contained 65 of 92 observed events. Only 10 events occurred among the 155 men with one vertebra.')
note(.205,'The model predicted 3.17% mean ten-year net risk. Kaplan–Meier estimated 2.91%. Counting 976 linked deaths as competing events gave 2.56% by Aalen–Johansen. AJ targets a different quantity. A clinical absolute-risk model should account for death explicitly.')
save()
page(5,'Decision and next steps','What would strengthen a submission?')
for i,(title,txt) in enumerate([
('1   Separate learned dependence from incremental value','Removing the interaction from the fitted score cost 0.90 AUROC points under outer selection but 0.18 under inner selection (−0.25 to +0.67). The model uses clinical inputs. Its accuracy advantage remains unproven.'),
('2   Test a simpler clinical contribution first','Use cross-fitted CT risk and a shrinkage clinical model as an additive baseline. Fit a small residual interaction only after fixing both main effects. Compare identical tuning budgets and include QCT.'),
('3   Validate spatial specificity','Try predefined anatomical regions or higher-resolution tokens with balanced scale weighting. Naive layer concatenation was weaker. Require consistent occlusion findings across seeds and clinical donor controls before interpreting tissue relevance.'),
('4   Secure a genuine test cohort','The v8 manifest has no independent test IDs. All 910 nominal test subjects appeared in development. Lock the target, censoring definition, models and comparison before evaluation on new subjects. Audit pretraining overlap.'),
('5   Publication judgment','A superiority claim is premature. A methodological study of how stopping and weak controls distort multimodal interpretation is possible. External replication, a second cohort or task, and explicit competing-risk modeling would materially strengthen it.')]):
 fig.text(.055,.788-i*.145,title,color=green,fontsize=14,weight='bold');note(.769-i*.145,txt)
save();pdf.close()
