"""Matched G4 diagnostic: fixed source rounds, XGBoost 3.2 CPU, no val selection."""
from pathlib import Path
import sys,json,time,hashlib
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'xgboost_3_2'))
sys.path.insert(0,str(ROOT/'repository'))
import numpy as np,pandas as pd,polars as pl,xgboost as xgb
from sklearn.metrics import roc_auc_score
from ctr.config import PathsConfig
from ctr.features.assemble import load_matrix
start=time.monotonic()
m=load_matrix(PathsConfig(ROOT/'data',ROOT/'work'),'train',('context','labels','exposure','history'))
a=pl.read_parquet(ROOT/'work/features/train/labels.parquet')
b=pl.read_parquet(ROOT/'evidence/cpu/labels_baseline_1072537.parquet')
checks={c:bool(np.array_equal(a[c].to_numpy(),b[c].to_numpy(),equal_nan=True)) for c in a.columns}
train=(m.meta['split']=='train').to_numpy(); val=(m.meta['split']=='val').to_numpy(); y=m.meta['clicked'].to_numpy()
fit=m.X.loc[train].reset_index(drop=True);valid=m.X.loc[val].reset_index(drop=True)
for c in m.categorical:
    vocab=np.unique(fit[c]);fit[c]=pd.Categorical(fit[c],categories=vocab);valid[c]=pd.Categorical(valid[c],categories=vocab)
df=xgb.QuantileDMatrix(fit,label=y[train],enable_categorical=True,nthread=2)
dv=xgb.QuantileDMatrix(valid,label=y[val],enable_categorical=True,nthread=2,ref=df)
params=json.loads((ROOT/'evidence/cpu/baseline.json').read_text())['params'];params['nthread']=2
history={}; print('START',xgb.__version__,'label equality',all(checks.values()),flush=True)
model=xgb.train(params,df,num_boost_round=1318,evals=[(dv,'diagnostic_val')],evals_result=history,verbose_eval=200)
scores={}
for n in [200,862,991,1151,1318]:
    p=model.predict(dv,iteration_range=(0,n));scores[str(n)]=float(roc_auc_score(y[val],p));np.save(ROOT/f'evidence/cpu/xgb32_val_{n}.npy',p)
model.save_model(ROOT/'evidence/cpu/xgb32_fixed1318.ubj')
r={'xgboost':xgb.__version__,'params':params,'scores':scores,'seconds':time.monotonic()-start,'labels_equal':checks,'features':list(m.X.columns),'trajectory':history}
(ROOT/'evidence/cpu/version_diagnostic.json').write_text(json.dumps(r,indent=2));print('RESULT',scores,flush=True)
