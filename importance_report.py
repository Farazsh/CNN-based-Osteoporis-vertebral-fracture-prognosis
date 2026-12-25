from pathlib import Path
import pandas as pd
from openpyxl.styles import Font,PatternFill
from openpyxl.formatting.rule import DataBarRule
from openpyxl.utils import get_column_letter
D=Path('survival_outputs/attention_hpo/importance')
a=pd.concat([pd.read_csv(D/f'fold{i}.csv') for i in range(4)])
assert len(a)==12000 and a.groupby(['field','seed','fold']).size().eq(100).all() and not a.isna().any().any()
names=dict(zip('GIAGE1 HWBMI XMMAXSQ FFHIP_EVER FFWST_EVER MHDIAB CARDIAC_ANY MUMEDOST TUDRPRWK TURSMOKE'.split(),['Age','BMI','Vertebral SQ grade','Hip fracture history','Wrist/forearm fracture history','Diabetes','Cardiac disease','Osteoporosis medication ever','Drinks per week','Smoking status']))
a.insert(0,'Predictor',a.field.map(names))
keys=['Predictor','field']
cols=['drop_auc_pp','drop_c_pp']
f=a.groupby(keys+['fold','seed'],as_index=False)[cols].mean()
b=f.groupby(keys+['fold'],as_index=False)[cols].mean()
r=b.groupby(keys).agg(AUROC_drop_pp=('drop_auc_pp','mean'),Harrell_C_drop_pp=('drop_c_pp','mean'),AUROC_fold_SD=('drop_auc_pp','std'),C_fold_SD=('drop_c_pp','std'),positive_AUC_folds=('drop_auc_pp',lambda z:(z>0).sum()),positive_C_folds=('drop_c_pp',lambda z:(z>0).sum())).reset_index().sort_values('AUROC_drop_pp',ascending=False)
print(r.round(3).to_string(index=False))
r.to_csv(D/'ranking.csv',index=False)
notes=['Trial 23. Exploratory permutation importance on the same outer validation folds used for selection.',
'Each variable shuffled 100 times per fold and seed (42, 123, 2026), carrying missingness with it.',
'CT and other variables fixed. Both attention and direct pathways updated. Same permutations across seeds.',
'Separate permutations within each cohort. Binary AUROC on MrOS-CNN (2549), Harrell C on MrOS-Full (3654).',
'Drop in percentage points = 100 × (original metric minus shuffled metric). Higher means more reliance.',
'Mean over shuffles and seeds within fold, then equal weight across four folds. SD describes folds, not uncertainty.',
'Negative values indicate improved performance after shuffling. They do not imply protection.',
'Importance is model specific. Correlated variables may substitute for one another. No causal inference.']
with pd.ExcelWriter(D/'clinical_importance.xlsx',engine='openpyxl') as w:
 for title,frame in [('Ranking',r),('Method',pd.DataFrame({'Interpretation':notes})),('By fold',b),('By seed and fold',f),('All shuffles',a)]:
  frame.to_excel(w,sheet_name=title,index=False)
  s=w.sheets[title];s.freeze_panes='B2'
  if title!='Method':s.auto_filter.ref=s.dimensions
  for c in s[1]:
   c.font=Font(color='FFFFFF',bold=True);c.fill=PatternFill('solid',fgColor='173653')
   s.column_dimensions[c.column_letter].width=132 if title=='Method' else 34 if c.column==1 else max(17,len(c.value)+4)
  for row in s.iter_rows(min_row=2):
   for c in row:
    if isinstance(c.value,float):c.number_format='0.000'
 for col in 'CD':w.sheets['Ranking'].conditional_formatting.add(f'{col}2:{col}11',DataBarRule(start_type='min',end_type='max',color='68B3C4'))
