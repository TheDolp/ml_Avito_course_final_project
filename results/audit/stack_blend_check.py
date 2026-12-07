"""Bounded temporal blending/stacking check on the two published strong ensembles."""
from pathlib import Path
import sys,json,time
import numpy as np,pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score,log_loss,brier_score_loss
ROOT=Path(__file__).resolve().parent;sys.path.insert(0,str(ROOT/'repository'))
from ctr.evaluation import paired_bootstrap
start=time.monotonic();v=pd.read_parquet(ROOT/'data/val.parquet',columns=['row_id','user_id','session_id','clicked','day_index','hour','minute'])
ts=v.day_index.astype(int)*1440+v.hour.astype(int)*60+v.minute.astype(int);cut=int(ts.median());early=(ts<cut).to_numpy();late=~early
shared=set(v.loc[early,'session_id'])&set(v.loc[late,'session_id']);fit=early&~v.session_id.isin(shared).to_numpy();y=v.clicked.to_numpy().astype(np.float64);scores={}
for name,folder in [('nine','submission'),('two','submission/mlp')]:
 root=ROOT/'repository'/folder;p=pd.read_csv(root/'val_predictions.csv');p=v[['row_id']].merge(p,on='row_id',validate='one_to_one').click_probability.to_numpy()
 slope,intercept=json.loads((root/'submission.json').read_text())['platt'];scores[name]=(logit(np.clip(p,1e-8,1-1e-8))-intercept)/slope

def platt(s):
 m=LogisticRegression(C=1e6,max_iter=1000).fit(s[fit,None],y[fit]);return m.predict_proba(s[late,None])[:,1],{'slope':float(m.coef_[0,0]),'intercept':float(m.intercept_[0])}
ps={};params={}
for name in ['nine','two']:ps[name],params[name]=platt(scores[name])
# Convex logit blend. Select weight exclusively on the purged early portion.
grid=[]
for alpha in np.linspace(0,1,11):
 s=alpha*scores['nine']+(1-alpha)*scores['two'];grid.append({'nine_weight':float(alpha),'fit_auc':float(roc_auc_score(y[fit],s[fit]))})
best=max(grid,key=lambda r:r['fit_auc']);alpha=best['nine_weight'];s=alpha*scores['nine']+(1-alpha)*scores['two'];ps['blend'],params['blend']=platt(s)
# Fixed regularization; no sweep of stacker hyperparameters.
X=np.column_stack([scores['nine'],scores['two']]);stack=make_pipeline(StandardScaler(),LogisticRegression(C=1,max_iter=1000)).fit(X[fit],y[fit])
ps['stack']=stack.predict_proba(X[late])[:,1]
rawcoef=stack[-1].coef_[0]/stack[0].scale_;rawintercept=stack[-1].intercept_[0]-rawcoef@stack[0].mean_
params['stack']={'C':1,'raw_logit_coefficients':rawcoef.tolist(),'intercept':float(rawintercept),'scaler_mean':stack[0].mean_.tolist(),'scaler_scale':stack[0].scale_.tolist()}
results={}
for name,p in ps.items():
 results[name]={'auc':float(roc_auc_score(y[late],p)),'logloss':float(log_loss(y[late],p)),'brier':float(brier_score_loss(y[late],p)),
 'auc_vs_nine':paired_bootstrap(y[late],ps['nine'],p,v.user_id.to_numpy()[late],1000,42).as_dict()}
 eps=np.finfo(float).eps;p1=np.clip(p,eps,1-eps);p0=np.clip(ps['nine'],eps,1-eps);yy=y[late]
 delta=-yy*np.log(p1)-(1-yy)*np.log1p(-p1)+yy*np.log(p0)+(1-yy)*np.log1p(-p0)
 group=pd.DataFrame({'u':v.user_id.to_numpy()[late],'d':delta}).groupby('u').d.agg(['sum','size']);rng=np.random.default_rng(42);boot=[]
 for _ in range(1000):
  w=rng.poisson(1,len(group));boot.append(float(w@group['sum']/(w@group['size'])))
 assert abs(float(delta.mean())-(results[name]['logloss']-results['nine']['logloss']))<1e-10
 results[name]['logloss_vs_nine']={'delta':float(delta.mean()),'ci_low':float(np.quantile(boot,.025)),'ci_high':float(np.quantile(boot,.975))}
 np.save(ROOT/f'evidence/stack_blend_{name}_late.npy',p)
r={'protocol':{'fit_rows':int(fit.sum()),'evaluation_rows':int(late.sum()),'cut':cut,'purged_sessions':len(shared),'selection':'weight maximizes early AUC; fixed logistic C=1; late evaluation only','limitation':'base models selected on full val; diagnostic holdout for meta-model only; reconstructed rounded logits; no per-member predictions available'},'input_logit_correlation':float(np.corrcoef(X.T)[0,1]),'blend_grid':grid,'chosen_nine_weight':alpha,'params':params,'results':results,'seconds':time.monotonic()-start}
(ROOT/'evidence/stack_blend.json').write_text(json.dumps(r,indent=2));print(json.dumps(r,indent=2),flush=True)
