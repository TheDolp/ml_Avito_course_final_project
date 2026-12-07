from pathlib import Path
import sys,json
import numpy as np,pandas as pd,xgboost as xgb
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'repository'))
from ctr.config import PathsConfig
from ctr.features.assemble import load_matrix
m=load_matrix(PathsConfig(ROOT/'data',ROOT/'work'),'train',('context','labels','exposure','history'))
t=(m.meta['split']=='train').to_numpy();v=(m.meta['split']=='val').to_numpy();h=m.X.loc[v].reset_index(drop=True)
for c in m.categorical:h[c]=pd.Categorical(h[c],categories=np.unique(m.X.loc[t,c]))
d=xgb.DMatrix(h,enable_categorical=True,nthread=2)
b=xgb.Booster(params={'nthread':2});b.load_model(ROOT/'evidence/cpu/xgb32_fixed1318.ubj')
p=b.predict(d,iteration_range=(0,200));q=np.load(ROOT/'evidence/cpu/xgb32_val_200.npy')
r={'load_version':xgb.__version__,'training_version':'3.2.0','prediction_matrix':'DMatrix','max_abs_diff':float(abs(p-q).max()),'mean_abs_diff':float(abs(p-q).mean())}
(ROOT/'evidence/cpu/crossload_dmatrix.json').write_text(json.dumps(r,indent=2));print(r)
