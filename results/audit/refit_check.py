from pathlib import Path
import sys,json
import numpy as np,polars as pl
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'repository'))
from ctr.evaluation import paired_bootstrap
meta=pl.read_parquet(ROOT/'work/cache/impressions.parquet').filter(pl.col('split')=='val')
y=meta['clicked'].to_numpy(); groups=meta['user_id'].to_numpy()
results={}
for variant in ['baseline','purged_sessions']:
    record=ROOT/f'evidence/cpu/{variant}.json'
    if not record.exists(): continue
    r=json.loads(record.read_text());reference=np.load(ROOT/f'evidence/cpu/{variant}_val_scale1.15.npy')
    results[variant]={}
    for scale in r['final']:
        p=np.load(ROOT/f'evidence/cpu/{variant}_val_scale{scale}.npy')
        results[variant][scale]=paired_bootstrap(y,reference,p,groups,n_boot=500,seed=1337).as_dict()
(ROOT/'evidence/refit_checks.json').write_text(json.dumps(results,indent=2));print(json.dumps(results,indent=2))
