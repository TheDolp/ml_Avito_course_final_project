from pathlib import Path
import sys,json
import numpy as np
import polars as pl
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'repository'))
from ctr.features.encodings import past_label_stats
f=pl.read_parquet(ROOT/'work/cache/impressions.parquet').with_columns(pl.lit('all').alias('everything'))
train=(f['split']=='train').to_numpy(); hours=f['ts'].to_numpy()//60
all_stats=past_label_stats(f,['everything'],train,hours)
own=past_label_stats(f,['session_id'],train,hours)
valid=train&(own[:,0]>0)&(all_stats[:,0]>own[:,0])
a=all_stats[valid]; b=own[valid]
diff=np.abs(a[:,1]/a[:,0]-(a[:,1]-b[:,1])/(a[:,0]-b[:,0]))
r={'affected_train_rows':int(valid.sum()),'share_train':float(valid.sum()/train.sum()),
'max_prior_difference':float(diff.max()),'p95_prior_difference':float(np.quantile(diff,.95)),
'mean_prior_difference':float(diff.mean()),'note':'Upper bound on induced neighbour-CTR change because smoothing multiplier is 20/(neighbour_count+20) <= 1. No AUC effect measured.'}
(ROOT/'evidence/knn_prior_real_data.json').write_text(json.dumps(r,indent=2));print(r)
