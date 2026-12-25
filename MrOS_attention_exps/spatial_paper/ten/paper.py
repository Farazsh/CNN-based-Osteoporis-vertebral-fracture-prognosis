from metrics import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'pdf.fonttype':42,'font.size':9})
d=Path('../LMDA2027_ten_seed')
d.mkdir(parents=True, exist_ok=True)
(d / "figures").mkdir(exist_ok=True)
def read(k):return pd.read_csv(out/(k+'.csv'))
S=read('Summary').set_index(['encoder','model','metric'])
F=read('Fold_ensemble').set_index(['encoder','model','fold'])
U=read('Seed_within_fold').set_index(['encoder','model','fold'])
P=read('Seed_tests')
names=dict(zip(models,['Initial CT','Continued CT','Direct adjustment','Query only','Both paths','Both paths + JS']))
labels=dict(zip(metrics,['5-year AUC','10-year AUC',"Harrell's C",'Binary AUROC','AUPRC']))
titles={'Frozen':'Pretrained BYOL','Cox':'Cox fine-tuned BYOL'}
def row(*x):return ' & '.join(x)+r' \\'
def ci(a,col='estimate'):return f'{a[col]:.2f} [{a["low"]:.2f}, {a["high"]:.2f}]'
def pm(x,y):return fr'{x:.2f} $\pm$ {y:.2f}'
def pv(x):return f'{x:.3f}' if x>=.001 else '$'+('%.2e'%x).replace('e-0',r'\times10^{-').replace('e-',r'\times10^{-')+'}$'
with (d/'results.tex').open('w') as f:
 for enc in encs:
  for i,m in enumerate(models):
   print(row(titles[enc] if i==0 else '',names[m],*[ci(S.loc[enc,m,k]) for k in metrics[:3]]),file=f)
  if enc=='Frozen':print(r'\hline',file=f)
fig,ax=plt.subplots(figsize=(3.42,2.1))
for j,k in enumerate(metrics[:2]):
 v=P[(P.family=='LMDA_C6')&(P.encoder=='Frozen')&(P.metric==k)].set_index('ref').loc[models[:-1]]
 ax.errorbar(v.delta,np.arange(5)+.22*j-.11,xerr=[v.delta-v.low,v.high-v.delta],label=labels[k],fmt=['o','s'][j],color=['#006AA5','#B94400'][j],ms=4,capsize=2,lw=1.15)
ax.axvline(0,color='.45',lw=.8,ls='--')
ax.set_yticks(range(5),[names[m] for m in models[:-1]])
ax.set_ylim(4.5,-.5)
ax.set_xlabel('AUC difference (percentage points)')
ax.legend(ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.35,.96),fontsize=8)
ax.spines[['top','right']].set_visible(False)
fig.subplots_adjust(left=.37,bottom=.22,right=.975,top=.86)
fig.savefig(d/'figures/horizons.pdf')
f=(d/'supplement.tex').open('w')
def put(*s):print(*s,file=f)
put(r"""\documentclass[10pt]{article}
\renewcommand{\rmdefault}{ptm}
\usepackage[T1]{fontenc}
\usepackage{amsmath}
\setlength{\textwidth}{7in}
\setlength{\oddsidemargin}{-.25in}
\setlength{\textheight}{9.45in}
\setlength{\topmargin}{-.68in}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{1.12}
\pagestyle{plain}
\begin{document}
{\Large\bfseries Supplementary results for vertebral fracture prognosis}""")
def start(fmt,*cols):
 put(r'\par\begingroup\small\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}'+fmt+r'@{}}\hline',row(*cols),r'\hline')
def end():put(r'\hline\end{tabular*}\par\endgroup')
for j,enc in enumerate(encs):
 if j:put(r'\newpage')
 put(r'\section*{S'+str(1+j)+'. Outer test folds with '+titles[enc]+'}')
 put(r'Each cell reports discrimination in percent after averaging ten log risks per participant. The final column gives the unweighted mean and sample SD of the four fold scores. The main paper instead pools participants before scoring. JS denotes the Jensen--Shannon attention penalty. Both two-path models use clinical profile dropout.')
 start('lrrrrr','Model',*[f'Fold {i}' for i in range(4)],r'Mean $\pm$ SD')
 for k in metrics:
  put(r'\multicolumn{6}{@{}l}{\textbf{'+labels[k]+r'}}\\')
  for m in models:
   a=S.loc[enc,m,k]
   put(row(names[m],*[f'{F.loc[enc,m,i][k]:.2f}' for i in range(4)],pm(a.fold_mean,a.fold_SD)))
 end()
 put('Fold sizes (fractures) in order are '+', '.join('%d (%d)'%(F.loc[enc,'Image',i].n,F.loc[enc,'Image',i].events) for i in range(4))+r'. The first three measures use all 3,654 participants. Binary AUROC and trapezoidal area under the precision--recall curve (AUPRC) use the historical subset of 2,549 men.')
 put(r'\textbf{Pooled binary performance.} Brackets give participant bootstrap 95\% intervals.')
 start('lrr','Model','Binary AUROC','AUPRC')
 for m in models:put(row(names[m],*[ci(S.loc[enc,m,k]) for k in metrics[3:]]))
 end()
for j,enc in enumerate(encs):
 put(r'\newpage\section*{S'+str(3+j)+'. Variation across seeds with '+titles[enc]+'}')
 put(r'Each fold column gives mean $\pm$ sample SD over ten separate model fits (\%). The last column summarizes the four fold means with their sample SD, following the aggregation order in the MIUA pretraining study. The paired tests use the ten individual seeds, each first averaged over four folds.')
 start('lrrrrr','Model',*[f'Fold {i}' for i in range(4)],'Across folds')
 for k in metrics:
  put(r'\multicolumn{6}{@{}l}{\textbf{'+labels[k]+r'}}\\')
  for m in models:
   a=U.loc[enc,m];v=a[k+'_mean']
   put(row(names[m],*[pm(v.loc[i],a.loc[i,k+'_std']) for i in range(4)],pm(v.mean(),v.std())))
 end()
 put(r'\subsection*{Fixed schedules}')
 start('lrrrrr','Test fold','Training folds','CT center','CT window','Adaptation center','Adaptation window')
 raw=read('All_480_runs')
 for i in range(4):
  cells=[]
  for m in ['Image','C6']:
   a=raw[(raw.model==m)&(raw.encoder==enc)&(raw.fold==i)]
   assert len(a[['center','start','end']].drop_duplicates())==1,(enc,i,m,len(a),raw.shape,raw.columns)
   b=a.iloc[0];cells.extend([str(b.center),f'{b.start}--{b.end}'])
  put(row(str(i),', '.join(str(x) for x in range(4) if x!=i),*cells))
 end()
 put('The CT center is the median of the three earlier selected durations for each encoder and fold. All adaptations share a previously selected schedule within that fold. No validation, hyperparameter search or checkpoint reselection was performed in this repetition.')
for j,typ in enumerate(['Frozen','Cox','encoder']):
 compare=typ=='encoder'
 put(r'\newpage\section*{S'+str(5+j)+'. '+('Cox fine-tuning versus pretrained BYOL' if compare else 'Both paths + JS versus controls with '+titles[typ])+'}')
 put(('For each model we tested whether Cox fine-tuning improves performance over pretrained BYOL.' if compare else 'We tested whether both paths with JS improve performance over the indicated comparator.')+r' The paired bootstrap difference and 95\% interval use pooled ensemble predictions. The seed difference averages ten matched differences of fold means. Both differences are in percentage points. Wins count positive seed differences. The $p$-values apply to the seed differences.')
 start('lrrrrrr','Model' if compare else 'Comparator',r'Pooled $\Delta$ [95\% CI]',r'Seed $\Delta$','Wins',r'$t_9$',r'Raw $p$',r'Holm $p$')
 for k in metrics:
  put(r'\multicolumn{7}{@{}l}{\textbf{'+labels[k]+r'}}\\')
  for a in P[P.metric==k].itertuples():
   if (compare and a.family.endswith('_encoder')) or (not compare and a.encoder==typ and a.family.endswith('_C6')):
    put(row(names[a.model if compare else a.ref],ci(a._asdict(),'delta'),f'{a.paired_mean:.3f}',str(a.wins),f'{a.t:.2f}',pv(a.p_raw),pv(a.p_Holm)))
 end()
 put(r"""\textbf{Inference.} Following the MIUA pretraining study, we used one-sided paired $t$-tests over matched runs and Holm adjustment at $\alpha=0.05$. Both encoders start from BYOL. The contrasts therefore address clinical conditioning and supervised fine-tuning. There is no randomly initialized encoder arm.

Holm families for JS versus controls span both encoders (30 survival tests and 20 binary tests separately). Encoder comparisons form separate families of 18 survival and 12 binary tests. All fits share participants. A small seed-based $p$-value indicates consistency across training runs on these data and can coexist with a participant interval spanning zero.""")
put(r"""\newpage\section*{S8. Pooling, resampling and sensitivity to score scale}
We retained all ten distinct seeds drawn with Python's SystemRandom from the ten-digit part of the unsigned 32-bit range.""")
put(', '.join(map(str,seeds))+'.')
put(r"""For each participant we averaged the checkpoint log risks in the fixed window, then averaged those scores across seeds. We concatenated the four disjoint test folds and drew 3,654 participants with replacement 5,000 times (seed 3824726093). All comparisons share the same draws. Binary endpoints use eligible participants in each draw. We report the 2.5th and 97.5th percentiles of scores or paired differences. These intervals condition on the fitted models, splits and training-fold censoring weights and exclude selection uncertainty.

The Cox partial likelihood leaves the origin of the score unspecified. Comparing patients across fitted models can therefore change the pooled ranking. Columns below show pooled scores under three conventions. Raw uses the main analysis. Standardized uses each fit's training mean and SD before seed averaging. Rank uses within-fold percentiles. The final column avoids cross-fold comparisons by averaging four fold scores.""")
start('llrrrr','Encoder','Metric','Raw','Standardized','Rank','Fold mean')
sens=read('Scale_sensitivity')
for enc in encs:
 for m in ['Image','C7d','C6']:
  put(r'\multicolumn{6}{@{}l}{\textbf{'+names[m]+r'}}\\')
  a=sens[(sens.encoder==enc)&(sens.model==m)].set_index('method')
  for i,k in enumerate(metrics[:3]):
   put(row(titles[enc] if not i else '',labels[k],*[f'{a.loc[v,k]:.2f}' for v in ['raw','training_z','within_fold_rank']],f'{S.loc[enc,m,k].fold_mean:.2f}'))
end()
put(r"""\subsection*{Reading the accompanying workbook}
Image denotes initial CT, C0 continued training, C7d direct adjustment, C7q query only, C7 both paths and C6 both paths with JS. The workbook contains all 480 evaluations with the fold and seed, the ten pairs used for inference, unrounded test statistics and a secondary analysis using separately pooled seed predictions. Selection during earlier model development limits generalization claims.
\newpage\section*{S9. Time-dependent precision and recall}
The historical binary AUPRC in S1--S7 uses a selected subset. Here we estimate cumulative/dynamic AUPRC for the full cohort. At each threshold, precision is the weighted fraction of predicted positives who fractured by the horizon. Recall is the weighted fraction of cases detected. We integrate by trapezoids, starting at recall zero and precision one.

Cases receive weight $1/\widehat G(T_i)$ at their fracture time. Controls observed beyond horizon $t$ receive $1/\widehat G(t)$. Earlier censoring receives zero weight. Each censoring survival function is fitted on the corresponding outer training folds. Estimates assume independent censoring. The 5,000 paired participant draws follow S8.
""")
pr=read('PR_horizons')
for year in [5,10]:
 sub=pr[pr.year==year];a=sub.iloc[0]
 put(fr'\subsection*{{{year}-year AUPRC (\%)}}')
 put(fr'{a.cases} cases, {a.controls} controls and {a.censored} censored by the horizon. Weighted prevalence was {a.prevalence:.2f}\%.')
 start('llrrrrr','Encoder','Model',r'Pooled [95\% CI]','Fold 0','Fold 1','Fold 2','Fold 3')
 for a in sub.itertuples():
  put(row(titles[a.encoder] if a.model=='Image' else '',names[a.model],ci(a._asdict()),*[f'{v:.2f}' for v in [a.fold0,a.fold1,a.fold2,a.fold3]]))
 end()
put(r"""\newpage\section*{S10. Paired comparisons of time-dependent AUPRC}
Differences are in percentage points. Pooled differences use the seed ensemble and paired participant intervals. Seed differences and one-sided paired tests use ten pairs of four-fold means. Holm adjustment covers both horizons within each family, with 20 clinical comparisons and 12 encoder comparisons. The tests are exploratory. Wins count positive seed differences.""")
pr=read('PR_tests')
for year in [5,10]:
 put(fr'\subsection*{{{year}-year comparisons}}')
 start('lrrrrrr','Model',r'Pooled $\Delta$ [95\% CI]',r'Seed $\Delta$','Wins',r'$t_9$',r'Raw $p$',r'Holm $p$')
 for a in pr[pr.year==year].itertuples():
  comp=a.family=='encoder'
  if (comp and a.model=='Image') or (not comp and a.ref=='Image'):
   title='Cox fine-tuning minus pretrained BYOL' if comp else titles[a.encoder]+', both paths + JS minus listed model'
   put(r'\multicolumn{7}{@{}l}{\textbf{'+title+r'}}\\')
  put(row(names[a.model if comp else a.ref],ci(a._asdict(),'delta'),f'{a.paired_mean:.3f}',str(a.wins),f'{a.t:.2f}',pv(a.p_raw),pv(a.p_Holm)))
 end()
put(r'\end{document}')
f.close()
