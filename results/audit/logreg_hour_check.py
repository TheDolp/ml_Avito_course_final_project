"""Check the planned cyclical-time hypothesis using the exactly reproduced H2b family."""
from pathlib import Path
import sys,json,time,dataclasses
import numpy as np
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'repository'))
from ctr.config import PathsConfig
from ctr.features.assemble import load_matrix
from ctr.experiments import EXPERIMENTS
from ctr.models.simple import LogisticModel
from ctr.models.base import ModelData
from ctr.evaluation import paired_bootstrap
from sklearn.metrics import roc_auc_score,log_loss
start=time.monotonic();cfg=EXPERIMENTS['h2b_logreg_transforms'];m=load_matrix(PathsConfig(ROOT/'data',ROOT/'work'),'train',cfg.blocks)
y=m.meta['clicked'].fill_null(0).to_numpy();t=(m.meta['split']=='train').to_numpy();v=(m.meta['split']=='val').to_numpy()
timeofday=(m.meta['ts'].to_numpy()%1440)/1440
m.X['hour_sin']=np.sin(2*np.pi*timeofday);m.X['hour_cos']=np.cos(2*np.pi*timeofday)
params=dict(cfg.model.params);params['columns']=(*params['columns'],'hour_sin','hour_cos')
model=LogisticModel(dataclasses.replace(cfg.model,params=params))
def data(mask):return ModelData(m.X.loc[mask].reset_index(drop=True),y[mask],[],np.flatnonzero(mask))
model.fit(data(t),None);p=model.predict(data(v));ref=np.load(ROOT/'work/runs/train/h2b_logreg_transforms/val_pred.npy')
bt=paired_bootstrap(y[v],ref,p,m.meta['user_id'].to_numpy()[v],500,42).as_dict()
r={'variant':'h2b_plus_hour_cycle','auc':float(roc_auc_score(y[v],p)),'baseline_auc':float(roc_auc_score(y[v],ref)),'logloss':float(log_loss(y[v],p)),'bootstrap':bt,'params':params,'iterations':model.best_iteration,'seconds':time.monotonic()-start,'coefficients':model.feature_importance()}
(ROOT/'evidence/logreg_hour.json').write_text(json.dumps(r,indent=2));np.save(ROOT/'evidence/logreg_hour_val.npy',p);print(json.dumps(r,indent=2))
