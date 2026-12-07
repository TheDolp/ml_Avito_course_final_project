"""Verify thread-count equivalence for the XGBoost 3.2 catalogue confirmation."""
from pathlib import Path
import sys,time,json
ROOT=Path(__file__).resolve().parent
while not (ROOT/'evidence/cpu/catalogue_xgb32.json').exists():time.sleep(5)
sys.path.insert(0,str(ROOT/'xgboost_3_2'));sys.path.insert(0,str(ROOT/'repository'))
import numpy as np,pandas as pd,xgboost as xgb
from ctr.config import PathsConfig
from ctr.features.assemble import load_matrix
m=load_matrix(PathsConfig(ROOT/'data',ROOT/'work'),'train',('context','labels','exposure','history'))
t=(m.meta['split']=='train').to_numpy();v=(m.meta['split']=='val').to_numpy();y=m.meta['clicked'].to_numpy()
f=m.X.loc[t].reset_index(drop=True);h=m.X.loc[v].reset_index(drop=True)
for c in m.categorical:
 z=np.unique(f[c]);f[c]=pd.Categorical(f[c],categories=z);h[c]=pd.Categorical(h[c],categories=z)
df=xgb.QuantileDMatrix(f,label=y[t],enable_categorical=True,nthread=6);dv=xgb.QuantileDMatrix(h,label=y[v],enable_categorical=True,nthread=6,ref=df)
params=json.loads((ROOT/'evidence/cpu/baseline.json').read_text())['params']
b=xgb.train(params,df,num_boost_round=200,verbose_eval=False);p=b.predict(dv);q=np.load(ROOT/'evidence/cpu/xgb32_val_200.npy')
r={'xgboost':xgb.__version__,'rounds':200,'threads':[2,6],'max_abs_diff':float(abs(p-q).max()),'mean_abs_diff':float(abs(p-q).mean())}
(ROOT/'evidence/cpu/xgb32_threads.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
