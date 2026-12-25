from pathlib import Path
import pandas as pd,numpy as np,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from openpyxl import load_workbook
from openpyxl.styles import Font,PatternFill
from openpyxl.worksheet.table import Table,TableStyleInfo
names=dict(Patient='Clinical queries + direct pathway',Constant10='10 learned constant queries + clinical',ImageMIL='Image-only MIL + clinical',Global='Global pooling + clinical',NoResidual='Clinical queries, no direct pathway',ShuffleTrain='Shuffled queries during training',NoPosition='No explicit coordinates',MIL_CT='Image-only MIL without clinical data',additive='Interaction removed after fitting',avg_query='Average query effect over donors',no_direct='Direct effect removed after fitting')
names.update({'Full10':'Cox full10 image-only encoder','Clinical':'Clinical-only Cox (faster fit)','ImageMIL vs MIL_CT':'Direct clinical gain with image MIL','Constant10 vs ImageMIL':'Ten versus one image-only queries'})
best=json.loads(Path('winners.json').read_text())
comp=pd.read_csv('comparisons.csv')
comp.insert(2,'description',comp.variant.map(names))
d=pd.DataFrame([json.loads(f.read_text()) for f in sorted(Path('diagnostics').glob('*.json'))])
perm=pd.read_csv('permutations.csv')
paths=sorted(Path('.').glob('*/C*/checkpoints.csv'))
allm=pd.concat([pd.read_csv(f) for f in paths],ignore_index=True).rename(columns={'architecture':'variant'})
allm['setting']=allm.setting.astype(int)
allm['selected_setting']=allm.setting==allm.variant.map(best)
allm['matched_setting']=allm.setting==0
assert allm.replay_max_error.max()<1e-6 and len(allm)==4*(136+2*sum(v!=0 for v in best.values())) and len(set(allm.checkpoint))==len(allm)
assert all(Path(f).exists() for k in ['checkpoint','curves','epoch_log'] for f in allm[k])
a=allm[allm.seed==42].groupby(['variant','setting'])[['val_auc','val_c','val_ap','brier10']].mean().reset_index()
a['objective']=(a.val_auc+a.val_c)/2
a['selected']=a.setting==a.variant.map(best)
a["in_search"]=a.setting<12
assert len(a)==104
extra=pd.concat(pd.read_csv(f) for f in sorted(Path('factorial').glob('Frozen*/checkpoints.csv'))).rename(columns={'architecture':'variant'})
assert len(extra)==12 and extra.replay_max_error.max()<1e-6
assert all(Path(f).exists() for k in ['checkpoint','curves','epoch_log'] for f in extra[k])
allm=pd.concat([allm.assign(encoder='Cox full10'),extra.assign(encoder='Frozen BYOL',selected_setting=False,matched_setting=False)],ignore_index=True)
d=pd.concat([d.assign(encoder='Cox full10'),pd.DataFrame([json.loads(f.read_text()) for f in sorted(Path('factorial').glob('*.json'))]).assign(encoder='Frozen BYOL')])
traces=[]
for row in allm.itertuples():
 z=pd.read_csv(row.epoch_log)
 z.insert(0,'fold',row.fold);z.insert(0,'configuration',row.configuration);z.insert(0,'variant',row.variant)
 z['selected']=z.epoch==row.best_epoch;traces.append(z)
meta=[
('Question','Do patient-specific clinical queries improve fracture ranking beyond additive effects and conventional image attention?'),
('Clinical controls','Clinical-only Cox uses the previous faster learning rate 0.03. Full10 alone uses its original single encoder fit. These are historical references.'),
('Contrasts','Rows named X vs Y use X minus Y. All other gains are Patient minus comparator. Percentage points.'),
('Frozen settings','C12 repeats the frozen A06 settings and initialization with the Cox encoder. Outside the 12 candidate grid.'),
('Encoder change','C12 minus original frozen A06 for the Patient advantage over each comparator. Joint fixed-prediction paired bootstrap.'),
('Importance','Trial 20. Shuffle one clinical feature and missing flag through both pathways. 100 repeats per fold, cohort and seed.'),
('Reproduction','Original Trial 20 and rerun agree on all checkpoint epochs. One fold–seed has minor score differences. See Reproduction.'),
('Data','Cox full10 SE-ResNet50 stage 3 only. Four development folds, seed 42, 123 and 2026. Binary AUROC on 2549 men, Harrell C on 3654 (92 events).'),
('Matched','C00 uses the Trial 20 attention settings. Training and scoring use the prior ablation implementation.'),
('Tuned','Same 12 settings per variant, including matched C00. Seed 42 selected by the average of AUROC and Harrell C. Winners checked with two more seeds.'),
('Overlap','Matched and Tuned reuse C00 whenever selected, including post-fit diagnostics. Each unique checkpoint appears once.'),
('Selection','Validation AUROC, patience 12, 100 epochs. Each epoch is one full-risk Efron Cox update. Same folds select and score. Hidden test set unused.'),
('Summary units','AUROC and C shown in percent with four-fold SD after averaging seeds. Gain = Patient minus comparator in percentage points. Positive favors Patient.'),
('Intervals','2000 paired participant bootstraps within fold, stratified by event, binary control or other. Percentile 95% intervals condition on fixed scores.'),
('Limitations','No refitting or selection in bootstrap. Unadjusted intervals omit uncertainty from model choice, training and reference averages. No equivalence test.'),
('Raw sheets','Raw metrics are fractions except columns labeled pp or pct. All hyperparameters shown even if a component is absent.'),
('Patient','10 separate clinical queries and a direct linear clinical pathway. Mean or learned aggregation.'),
('Constant10','10 trainable, participant-independent queries, preserving the direct clinical input.'),
('ImageMIL','One learned image query with multihead pooling plus a direct clinical branch. MIL_CT removes that branch.'),
('Global','Mean spatial pooling per vertebra, average available vertebrae and add clinical predictors.'),
('NoResidual','Retrained with direct clinical inputs zeroed. NoPosition removes explicit grid and level encoding. CNN retains implicit structure.'),
('ShuffleTrain','Joint clinical profiles including missingness reassigned every training epoch. Clinical residual stays correct. Evaluate using true queries.'),
('Permutation','Separate inference test. 500 joint profile permutations per fold and seed within each scoring cohort. CT and clinical residual fixed.'),
('Shuffle caution','This breaks clinical main effects carried through attention and creates mismatches. Shuffle score loss is not an estimate of interaction alone.'),
('Crossed grid','Let f(i,j) be the fitted log hazard for image i and clinical profile j, including direct clinical contribution j. Evaluate all pairs inside each validation fold.'),
('additive','Keep row mean + column mean minus grand mean at each observed pair. Removes nonadditivity on log hazard scale under the product of empirical marginals.'),
('avg_query','Average attended image score across donors, retaining original direct clinical effect. no_direct keeps the observed attended score without the direct term.'),
('Interaction variance','Residual variance divided by total score variance on the crossed grid. Synthetic image-profile combinations may be unrealistic.'),
('attention_TV','Average total variation of spatial attention after a clinical swap, across 50 permutations, patients, queries and heads. Not a causal explanation.')]
meta.append(('Additional control','Frozen BYOL with Trial 20 settings, 12 patient-query fits outside the Cox search. Encoders compares both settings on both encoders.'))
books={'Comparisons':comp,'Methods':pd.DataFrame(meta,columns=['Item','Explanation']),'Fold results':pd.read_csv('paired_folds.csv'),'Query tests':d,'Shuffle repeats':perm,'Search':a,'Settings':pd.DataFrame(json.loads(Path('settings.json').read_text())).drop(columns=['arch']),'Checkpoints':allm,'Epochs':pd.concat(traces)}
books['Settings'].insert(0,'setting',range(13))
books.update({'Encoders':pd.read_csv('encoder_summary.csv'),'Encoder change':pd.read_csv('encoder_contrasts.csv'),'Importance':pd.read_csv('importance.csv'),'Reproduction':pd.read_csv('reproduction.csv')})
allm.to_csv('checkpoint_index.csv',index=False)
with pd.ExcelWriter('Cox_clinical_conditioning.xlsx',engine='openpyxl') as w:
 for j,(title,df) in enumerate(books.items()):
  df.to_excel(w,sheet_name=title,index=False)
  s=w.sheets[title];s.freeze_panes='B2' if title=='Methods' else 'C2'
  t=Table(displayName='Results'+str(j),ref=s.dimensions);t.tableStyleInfo=TableStyleInfo(name='TableStyleMedium2',showRowStripes=True);s.add_table(t)
  for cell in s[1]:
   cell.font=Font(color='FFFFFF',bold=True);cell.fill=PatternFill('solid',fgColor='183554')
   s.column_dimensions[cell.column_letter].width=max(16,len(cell.value)+4,180 if cell.value=='Explanation' else 26 if cell.value in ('Item','variant') else 49 if cell.value in ('checkpoint','curves','epoch_log','description') else 0)
  for row in s.iter_rows(min_row=2):
   for c in row:
    k=df.columns[c.column-1]
    if isinstance(c.value,float):c.number_format='0.000' if title=='Comparisons' else '0.000000'
    if k in ['checkpoint','curves','epoch_log']:c.hyperlink=c.value;c.style='Hyperlink'
print('rows',[(s.title,s.max_row) for s in load_workbook('Cox_clinical_conditioning.xlsx',read_only=True)])
tab=comp.query('design=="Matched"').set_index('variant').loc[['additive','Constant10','ImageMIL','Global','MIL_CT','NoResidual','NoPosition','ShuffleTrain']]
fig,axes=plt.subplots(1,2,figsize=(12,5.9));fig.subplots_adjust(left=.31,right=.96,wspace=.16,bottom=.18,top=.76)
for j,(ax,k,lab) in enumerate(zip(axes,['auc','c'],['Binary AUROC','Harrell’s C'])):
 y=np.arange(len(tab));mean=tab[k+'_gain_pp']
 ax.axvline(0,color='#273F4B',lw=1,ls='--')
 ax.errorbar(mean,y,xerr=[mean-tab[k+'_lo'],tab[k+'_hi']-mean],fmt='o',color=['#006AA6','#BE4F05'][j],capsize=3)
 ax.set_yticks(y,tab.description if j==0 else ['']*len(y));ax.set_ylim(len(y)-.5,-.5)
 ax.set_xlim(min(-1.0,tab[k+"_lo"].min()-.2),max(2.1,tab[k+"_hi"].max()+.2));ax.spines[['left','right','top']].set_visible(False)
 ax.grid(axis='y',alpha=.15);ax.set_title(lab,weight='bold',color='#173752')
 ax.set_xlabel('Difference in percentage points')
fig.text(.04,.92,'Do patient-specific clinical queries improve risk ranking?',fontsize=18,color='#153754',weight='bold')
fig.text(.04,.85,'Cox full10   •   Trial 20 controls   •   Positive differences favor patient-specific queries with the direct clinical pathway.',fontsize=11)
fig.text(.04,.045,'95% paired bootstrap intervals condition on the selected models. Validation folds were reused for selection and evaluation.',fontsize=10)
fig.savefig('paired_effects.png',dpi=160)
