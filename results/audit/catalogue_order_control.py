"""Train-only preprocessing at fixed purged-baseline rounds, preserving feature order."""
from pathlib import Path
import time
ROOT=Path(__file__).resolve().parent
# Reuse the CPU slot released by the short-day experiment.
while not (ROOT/'evidence/cpu/day1_only.json').exists():time.sleep(5)
source=(ROOT/'cpu_experiments.py').read_text()
exec(compile(source[:source.index('tables=load_tables(paths);')],str(ROOT/'cpu_experiments.py'),'exec'))
start=time.monotonic();tables=load_tables(paths);mat=load_matrix(paths,'train',BLOCKS);base=mat.X
meta=mat.meta;y=meta['clicked'].fill_null(0).to_numpy().astype(np.float32)
train=meta['split'].to_numpy()=='train';val=meta['split'].to_numpy()=='val'
X,stats=frozen_context(tables,train,base)
order=[c for c in base.columns if c in X]+[c for c in X if c not in base]
X=X[order]
record=json.loads((OUT/'purged_sessions.json').read_text());rounds=record['final']['1.15']['rounds']
dfit,vocab=matrix(X,train,mat.categorical);dvalid,_=matrix(X,val,mat.categorical,vocab,dfit)
model=xgb.train(PARAMS,dfit,num_boost_round=rounds,evals=[(dvalid,'diagnostic_val')],verbose_eval=200)
p=model.predict(dvalid);np.save(OUT/'catalogue_order_control.npy',p)
ref=np.load(OUT/'purged_sessions_val_scale1.15.npy')
bt=paired_bootstrap(y[val],ref,p,meta['user_id'].to_numpy()[val],n_boot=500,seed=42).as_dict()
r={'variant':'catalogue_order_control','auc':float(roc_auc_score(y[val],p)),'rounds':rounds,'bootstrap':bt,'stats':stats,'n_features':len(order),'same_feature_set':set(order)==set(base.columns),'seconds':time.monotonic()-start}
(OUT/'catalogue_order_control.json').write_text(json.dumps(r,indent=2));model.save_model(OUT/'catalogue_order_control.ubj');print('RESULT',r,flush=True)
