"""Read-only dataset/submission audit. Run from any working directory."""
from pathlib import Path
import json, sys, hashlib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from sklearn.linear_model import LogisticRegression
from sklearn.isotonic import IsotonicRegression

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'repository'))
from ctr.evaluation import paired_bootstrap

def metrics(y, p):
    return dict(auc=float(roc_auc_score(y, p)), logloss=float(log_loss(y,p)),
                brier=float(brier_score_loss(y,p)), mean_probability=float(np.mean(p)))

cols = ['row_id','user_id','request_id','session_id','item_id','day_index','hour','minute','history_count','category']
data = {}
out = {'files': {}, 'splits': {}, 'overlaps': {}}
for name in ['train','val','test']:
    path = ROOT/'data'/f'{name}.parquet'
    d = pd.read_parquet(path, columns=cols + ([] if name=='test' else ['clicked']))
    d['ts'] = d.day_index.astype(int)*1440 + d.hour.astype(int)*60 + d.minute.astype(int)
    data[name] = d
    out['files'][name] = dict(bytes=path.stat().st_size, sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    out['splits'][name] = dict(n=len(d), unique_rows=int(d.row_id.nunique()),
        ts_min=int(d.ts.min()), ts_max=int(d.ts.max()),
        ctr=None if name=='test' else float(d.clicked.mean()),
        history_empty=float((d.history_count==0).mean()))
for a,b in [('train','val'),('val','test'),('train','test')]:
    out['overlaps'][f'{a}_{b}'] = {k: len(set(data[a][k]) & set(data[b][k]))
        for k in ['row_id','request_id','session_id','user_id','item_id']}
t=data['train']; v=data['val']; y=v.clicked.to_numpy()
def boundary(d,cut):
    left=d[d.ts<cut]; right=d[d.ts>=cut]
    shared=set(left.session_id)&set(right.session_id)
    return dict(cut=cut,left_rows=len(left),right_rows=len(right),
        shared_sessions=len(shared),left_rows_in_shared=int(left.session_id.isin(shared).sum()),
        right_rows_in_shared=int(right.session_id.isin(shared).sum()),
        shared_requests=len(set(left.request_id)&set(right.request_id)))
out['inner_splits'] = [boundary(t,c) for c in [1440,1920,2160,2400]]
out['submissions']={}; preds={}; raw={}
for name,folder in [('ensemble9','submission'),('ensemble2','submission/mlp')]:
    root=ROOT/'repository'/folder
    report=json.loads((root/'submission.json').read_text())
    for split,filename in [('val','val_predictions.csv'),('test','sample_submission.csv')]:
        p=pd.read_csv(root/filename)
        assert p.columns.tolist()==['row_id','click_probability']
        assert p.row_id.is_unique and set(p.row_id)==set(data[split].row_id)
        assert np.isfinite(p.click_probability).all() and p.click_probability.between(0,1).all()
        aligned=data[split][['row_id']].merge(p,on='row_id',how='left',validate='one_to_one').click_probability.to_numpy()
        rec=dict(n=len(p), exact_parquet_order=bool((p.row_id.to_numpy()==data[split].row_id.to_numpy()).all()))
        if split=='val':
            rec.update(metrics(y,aligned)); preds[name]=aligned
            slope,intercept=report['platt']
            raw[name]=(logit(np.clip(aligned,1e-8,1-1e-8))-intercept)/slope
        out['submissions'][f'{name}_{split}']=rec
out['ensemble9_vs_2']=paired_bootstrap(y,preds['ensemble2'],preds['ensemble9'],v.user_id.to_numpy(),n_boot=1000,seed=20261206).as_dict()
out['segments']={}
for key,mask in {
    **{f'category_{c}':v.category.eq(c).to_numpy() for c in sorted(v.category.unique())},
    'cold_item':~v.item_id.isin(t.item_id).to_numpy(),
    'new_user':~v.user_id.isin(t.user_id).to_numpy(),
    'empty_history':v.history_count.eq(0).to_numpy(),
    'early_val':v.ts.lt(2880+8*60).to_numpy(),
    'late_val':v.ts.ge(2880+8*60).to_numpy(),
}.items():
    out['segments'][key]={'n':int(mask.sum()),**{name:metrics(y[mask],p[mask]) for name,p in preds.items()}}
# Recover uncalibrated ensemble logits from known monotone Platt transform.
# Rounded saved CSV values limit precision; this is explicitly a diagnostics run.
cut=int(v.ts.median()); early=(v.ts<cut).to_numpy(); late=~early
shared=set(v.loc[early,'session_id'])&set(v.loc[late,'session_id'])
fit=early&~v.session_id.isin(shared).to_numpy()
out['calibration_protocol']={**boundary(v,cut),'fit_rows_after_purge':int(fit.sum()),
    'caveat':'base models selected on full val; logits reconstructed from 8-decimal probabilities'}
out['calibration']={}
for name,s in raw.items():
    lr=LogisticRegression(C=1e6,max_iter=1000).fit(s[fit,None],y[fit])
    iso=IsotonicRegression(out_of_bounds='clip').fit(s[fit],y[fit])
    candidates={'raw':expit(s[late]),'platt_early':lr.predict_proba(s[late,None])[:,1],
                'isotonic_early':iso.predict(s[late]),'published_full_val_platt':preds[name][late]}
    out['calibration'][name]={key:metrics(y[late],p) for key,p in candidates.items()}
    for key in ['platt_early','isotonic_early']:
        # Paired clustered bootstrap for logloss difference on the late holdout.
        eps=np.finfo(np.float64).eps
        p=np.clip(candidates[key],eps,1-eps); q=np.clip(candidates['raw'],eps,1-eps); yy=y[late]
        delta=-(yy*np.log(p)+(1-yy)*np.log1p(-p))+(yy*np.log(q)+(1-yy)*np.log1p(-q))
        group=pd.DataFrame({'u':v.user_id.to_numpy()[late],'d':delta}).groupby('u').d.agg(['sum','size'])
        rng=np.random.default_rng(42); values=[]
        for _ in range(1000):
            w=rng.poisson(1,len(group)); values.append(float(np.dot(w,group['sum'])/np.dot(w,group['size'])))
        out['calibration'][name][key]['logloss_delta_vs_raw']={
            'delta':float(delta.mean()),'ci_low':float(np.quantile(values,.025)),'ci_high':float(np.quantile(values,.975))}
(ROOT/'evidence'/'data_audit.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
print(json.dumps(out,indent=2,ensure_ascii=False))
