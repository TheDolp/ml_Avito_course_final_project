"""Confirm train-only context on original XGBoost 3.2, fixed published G4 rounds."""
from pathlib import Path
import time,sys
ROOT=Path(__file__).resolve().parent
while not (ROOT/'evidence/cpu/catalogue_order_control.json').exists():time.sleep(5)
sys.path.insert(0,str(ROOT/'xgboost_3_2'))
source=(ROOT/'cpu_experiments.py').read_text()
exec(compile(source[:source.index('tables=load_tables(paths);')],str(ROOT/'cpu_experiments.py'),'exec'))
start=time.monotonic();tables=load_tables(paths);mat=load_matrix(paths,'train',BLOCKS);base=mat.X
meta=mat.meta;y=meta['clicked'].fill_null(0).to_numpy().astype(np.float32)
train=meta['split'].to_numpy()=='train';val=meta['split'].to_numpy()=='val'
X,stats=frozen_context(tables,train,base);order=[c for c in base if c in X]+[c for c in X if c not in base];X=X[order]
dfit,vocab=matrix(X,train,mat.categorical);dvalid,_=matrix(X,val,mat.categorical,vocab,dfit)
model=xgb.train(PARAMS,dfit,num_boost_round=1318,evals=[(dvalid,'diagnostic_val')],verbose_eval=200)
p=model.predict(dvalid);np.save(OUT/'catalogue_xgb32_val.npy',p)
ref=np.load(OUT/'xgb32_val_1318.npy');bt=paired_bootstrap(y[val],ref,p,meta['user_id'].to_numpy()[val],500,42).as_dict()
r={'variant':'catalogue_xgb32','xgboost':xgb.__version__,'auc':float(roc_auc_score(y[val],p)),'rounds':1318,'bootstrap':bt,'stats':stats,'n_features':len(order),'same_feature_set':set(order)==set(base.columns),'seconds':time.monotonic()-start}
(OUT/'catalogue_xgb32.json').write_text(json.dumps(r,indent=2));model.save_model(OUT/'catalogue_xgb32.ubj');print('RESULT',r,flush=True)
