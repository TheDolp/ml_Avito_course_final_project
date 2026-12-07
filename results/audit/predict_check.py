from pathlib import Path
import sys,json,time
import numpy as np,pandas as pd,polars as pl,xgboost as xgb
from sklearn.metrics import roc_auc_score
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'repository'))
from ctr.config import PathsConfig
from ctr.features.assemble import load_matrix
m=load_matrix(PathsConfig(ROOT/'data',ROOT/'work'),'train',('context','labels','exposure','history'))
train=(m.meta['split']=='train').to_numpy(); val=(m.meta['split']=='val').to_numpy()
f=m.X.loc[val].reset_index(drop=True)
for c in m.categorical: f[c]=pd.Categorical(f[c],categories=np.unique(m.X.loc[train,c]))
b=xgb.Booster(params={'nthread':2});b.load_model(ROOT/'evidence/cpu/baseline.ubj')
d=xgb.DMatrix(f,enable_categorical=True,nthread=2)
p=b.predict(d,iteration_range=(0,991));q=np.load(ROOT/'evidence/cpu/baseline_val_scale1.15.npy')
y=m.meta['clicked'].to_numpy()[val]
r={'dmatrix_auc':float(roc_auc_score(y,p)),'quantile_auc':float(roc_auc_score(y,q)), 'max_abs_diff':float(abs(p-q).max()),'mean_abs_diff':float(abs(p-q).mean())}
(ROOT/'evidence/prediction_matrix_check.json').write_text(json.dumps(r,indent=2));np.save(ROOT/'evidence/baseline_dmatrix.npy',p);print(r,flush=True)
