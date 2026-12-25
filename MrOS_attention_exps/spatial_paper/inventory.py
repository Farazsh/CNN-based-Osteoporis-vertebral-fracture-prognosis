import os
import pandas as pd,json
from pathlib import Path
s=json.loads(Path(os.environ['MROS_SPLIT_JSON']).read_text())
ref=pd.read_csv('../../survival_outputs/figures_en/oof.csv').set_index('SubjectID')
f=pd.read_sas(os.environ['MROS_EFAUG21'],encoding='latin1').set_index('ID').reindex(ref.index)
r=pd.read_csv(Path(json.loads(Path('../../survival_outputs/extracted_features/extraction_config.json').read_text())['labels']),sep=';').drop_duplicates('SubjectID').set_index('SubjectID').loc[ref.index]
print(len(s['test']),pd.crosstab(r.Dataset,r.Split1),pd.crosstab(r.Dataset,r.index.map({i:k for k,v in s['train'].items() for i in v})))
print(f[['EFSTATUS','FUCDTIME']].isna().sum(),pd.crosstab(f.EFSTATUS,ref.TimeToFrax==f.FUCDTIME))
print('deaths by horizon with event earlier, same, after',[(f.EFSTATUS.eq(1)&f.FUCDTIME.le(3652.5)&ref.IF10SQ1.eq(1)&c).sum() for c in [ref.TimeToFrax<f.FUCDTIME,ref.TimeToFrax==f.FUCDTIME,ref.TimeToFrax>f.FUCDTIME]])
print('early censor same death',((ref.TimeToFrax<=3652.5)&(ref.TimeToFrax==f.FUCDTIME)&f.EFSTATUS.eq(1)&ref.IF10SQ1.eq(0)).sum())
print('late labels',sum((ref.TimeToFrax>3652.5)&ref.IF10SQ1.eq(1)))
