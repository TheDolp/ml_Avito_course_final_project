"""One factor: XGBoost version, 200 rounds, 2 threads, identical cached features."""
from pathlib import Path
import sys,json,time,gc
ROOT=Path(__file__).resolve().parent
while not (ROOT/'evidence/cpu/version_diagnostic.json').exists():time.sleep(5)
sys.path.insert(0,str(ROOT/'repository'))
import numpy as np,pandas as pd,xgboost as xgb
from sklearn.metrics import roc_auc_score
from ctr.config import PathsConfig
from ctr.features.assemble import load_matrix
m=load_matrix(PathsConfig(ROOT/'data',ROOT/'work'),'train',('context','labels','exposure','history'))
t=(m.meta['split']=='train').to_numpy();v=(m.meta['split']=='val').to_numpy(); y=m.meta['clicked'].to_numpy()
f=m.X.loc[t].reset_index(drop=True);h=m.X.loc[v].reset_index(drop=True)
for c in m.categorical:
 z=np.unique(f[c]);f[c]=pd.Categorical(f[c],categories=z);h[c]=pd.Categorical(h[c],categories=z)
df=xgb.QuantileDMatrix(f,label=y[t],enable_categorical=True,nthread=2)
dv=xgb.QuantileDMatrix(h,label=y[v],enable_categorical=True,nthread=2,ref=df)
params=json.loads((ROOT/'evidence/cpu/baseline.json').read_text())['params'];params['nthread']=2
model=xgb.train(params,df,num_boost_round=200,evals=[(dv,'matched_val')],verbose_eval=100)
p=model.predict(dv);q=np.load(ROOT/'evidence/cpu/xgb32_val_200.npy')
b=xgb.Booster(params={'nthread':2});b.load_model(ROOT/'evidence/cpu/baseline.ubj');six=b.predict(dv,iteration_range=(0,200))
b32=xgb.Booster(params={'nthread':2});b32.load_model(ROOT/'evidence/cpu/xgb32_fixed1318.ubj');cross=b32.predict(dv,iteration_range=(0,200))
r={'fixed_rounds':200,'new_version':xgb.__version__,'new_auc':float(roc_auc_score(y[v],p)), 'xgb32_auc':float(roc_auc_score(y[v],q)), 'new_vs_six_thread_max_diff':float(abs(p-six).max()),'new_six_thread_auc':float(roc_auc_score(y[v],six)), 'cross_load_xgb32_max_diff':float(abs(q-cross).max()),'new_vs_xgb32_mean_diff':float(abs(p-q).mean())}
np.save(ROOT/'evidence/cpu/xgb34_2thread_200.npy',p)
(ROOT/'evidence/cpu/matched_version.json').write_text(json.dumps(r,indent=2));print(r,flush=True)
