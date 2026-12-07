"""Controlled CPU experiments; imports the audited repository without editing it."""
from pathlib import Path
import sys, json, time, logging, dataclasses, gc
import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb
from sklearn.metrics import roc_auc_score, log_loss
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'repository'))
from ctr.config import PathsConfig, CATEGORICAL_ATTRIBUTES
from ctr.data.tables import load_tables
from ctr.features.assemble import load_matrix
from ctr.features.registry import BuildContext,time_blocks
from ctr.features.labels import _label_columns
from ctr.features.context import _multi_hot
from ctr.evaluation import paired_bootstrap

logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
log=logging.getLogger('audit')
paths=PathsConfig(ROOT/'data', ROOT/'work')
OUT=ROOT/'evidence'/'cpu'; OUT.mkdir(exist_ok=True)
BLOCKS=('context','labels','exposure','history')
PARAMS=dict(objective='binary:logistic',eval_metric='auc',device='cpu',tree_method='hist',
    learning_rate=.02,max_depth=7,min_child_weight=50,subsample=.8,colsample_bytree=.6,
    reg_lambda=5.,max_cat_to_onehot=4,max_cat_threshold=64,seed=42,nthread=6)

def frozen_context(tables, fit, original):
    """Vocabulary/top elements/catalogue statistics are fitted only on allowed rows."""
    frame=tables.impressions; reference=frame.filter(pl.Series(fit))
    result=original.copy()
    stats={'unknown_categories':{},'changed_numeric_rows':{}}
    for c in CATEGORICAL_ATTRIBUTES:
        s=frame[c].cast(pl.String); r=reference[c].cast(pl.String)
        if c=='condition_clothing': s=s.str.strip_chars('"'); r=r.str.strip_chars('"')
        vocab=sorted(r.drop_nulls().unique().to_list()); mapping={v:i for i,v in enumerate(vocab)}
        encoded=s.replace_strict(mapping,default=-1,return_dtype=pl.Int32).to_numpy()
        stats['unknown_categories'][c]=int(((encoded==-1)&~s.is_null().to_numpy()).sum())
        result[c]=encoded
    for c in ['materials','season']:
        existing=[x for x in result if x.startswith(c+'_has_')]
        result=result.drop(columns=existing)
        tops=_multi_hot(reference[c],c)
        parts=frame[c].fill_null('').str.strip_chars('[]').str.split(',')
        for column in tops:
            elem=column[len(c+'_has_'):]
            result[column]=parts.list.contains(elem).to_numpy().astype(np.int8)
    known=pl.concat([reference.select('item_id'),tables.history.filter(
        pl.col('user_id').is_in(reference['user_id'].unique().implode())).select('item_id')]).unique()
    ref=tables.items.filter(pl.col('item_id').is_in(known['item_id'].implode())).to_pandas()
    all_items=tables.items.to_pandas(); idx=tables.row_item_index
    def keyframe(df,keys):
        return df[keys].astype('string').fillna('__missing__').agg('|'.join,axis=1).to_numpy()
    for df in [ref,all_items]:
        df['__log']=np.log1p(np.maximum(df.price.to_numpy(),0))
        df['__condition']=df.condition.fillna(df.condition_furniture)
    for name,keys in {'subcat':['subcategory'],'brand':['subcategory','brand'],
                       'condition':['subcategory','__condition']}.items():
        rk=keyframe(ref,keys); ak=keyframe(all_items,keys); values=all_items['__log'].to_numpy()
        pools={k:np.sort(g['__log'].to_numpy()) for k,g in ref.assign(__key=rk).groupby('__key')}
        default=np.sort(ref['__log'].to_numpy()); gaps=np.empty(len(all_items)); ranks=np.empty(len(all_items))
        for k in np.unique(ak):
            m=ak==k; pool=pools.get(k,default)
            gaps[m]=values[m]-np.median(pool)
            ranks[m]=(np.searchsorted(pool,values[m],side='left')+np.searchsorted(pool,values[m],side='right')+1)/(2*len(pool))
        for col,val in [(f'price_gap_{name}',gaps)]+([(f'price_rank_{name}',ranks)] if name=='subcat' else []):
            new=val[idx].astype(np.float32)
            stats['changed_numeric_rows'][col]=int((~np.isclose(result[col],new,equal_nan=True)).sum())
            result[col]=new
    stats['catalogue_items']=len(ref)
    return result,stats

def feature_frame(base, tables, labelled, variant, label_columns, frozen_fit=None):
    X=base.copy()
    if variant=='frozen_catalogue':
        X,stats=frozen_context(tables, frozen_fit, X)
        (OUT/f'catalogue_{int(labelled.sum())}.json').write_text(json.dumps(stats,indent=2))
    if variant=='hour_cycle':
        hour=(tables.impressions['ts'].to_numpy()%1440)/1440
        X['hour_sin']=np.sin(2*np.pi*hour).astype(np.float32)
        X['hour_cos']=np.cos(2*np.pi*hour).astype(np.float32)
    ctx=BuildContext(tables,labelled,time_blocks(tables))
    bucket=tables.impressions['ts'].to_numpy()//(360 if variant=='labels_6h' else 60)
    cache=OUT/f'labels_{variant}_{int(labelled.sum())}.parquet'
    if cache.exists(): block=pl.read_parquet(cache)
    else:
        block=pl.DataFrame(_label_columns(ctx,bucket).columns); block.write_parquet(cache)
    for c in label_columns: X[c]=block[c].to_numpy()
    return X

def matrix(X, mask, cats, vocab=None, ref=None):
    f=X.loc[mask].reset_index(drop=True)
    if vocab is None: vocab={c:np.unique(f[c]) for c in cats}
    for c in cats: f[c]=pd.Categorical(f[c],categories=vocab[c])
    return xgb.QuantileDMatrix(f,label=y[mask],enable_categorical=True,ref=ref,nthread=6),vocab

tables=load_tables(paths); mat=load_matrix(paths,'train',BLOCKS); base=mat.X
meta=mat.meta; y=meta['clicked'].fill_null(0).to_numpy().astype(np.float32)
ts=meta['ts'].to_numpy(); split=meta['split'].to_numpy(); session=meta['session_id'].to_numpy()
train=split=='train'; val=split=='val'; inner=train&(ts>=2400); initial=train&(ts<2400)
cross=np.intersect1d(session[initial],session[inner]); purged=initial&~pd.Series(session).isin(cross).to_numpy()
label_columns=pl.read_parquet(paths.feature_dir/'train'/'labels.parquet').columns
variants=['baseline','purged_sessions','frozen_catalogue','hour_cycle','labels_6h','day1_only']
all_results={}
for variant in variants:
    summary=OUT/f'{variant}.json'
    if summary.exists(): all_results[variant]=json.loads(summary.read_text()); continue
    start=time.monotonic(); log.info('START %s',variant)
    label_fit=initial if variant=='baseline' else purged
    fit=label_fit & ((ts>=1440) if variant=='day1_only' else True)
    X=feature_frame(base,tables,label_fit,variant,label_columns,frozen_fit=label_fit)
    dfit,vocab=matrix(X,fit,mat.categorical); dvalid,_=matrix(X,inner,mat.categorical,vocab,dfit)
    model=xgb.train(PARAMS,dfit,num_boost_round=1800,evals=[(dvalid,'tune')],
        early_stopping_rounds=100,verbose_eval=200)
    rounds=int(model.best_iteration+1); tune_pred=model.predict(dvalid,iteration_range=(0,rounds))
    np.save(OUT/f'{variant}_tune.npy',tune_pred)
    tune_auc=float(roc_auc_score(y[inner],tune_pred))
    del dfit,dvalid,X,model; gc.collect()
    X=feature_frame(base,tables,train,variant,label_columns,frozen_fit=train)
    full_fit=train&((ts>=1440) if variant=='day1_only' else True)
    dfit,vocab=matrix(X,full_fit,mat.categorical); dvalid,_=matrix(X,val,mat.categorical,vocab,dfit)
    # Same predefined refit multiplier for all controlled comparisons. Extra scales are a sensitivity check.
    scales=[1.0,1.15,float(full_fit.sum()/fit.sum())] if variant in ['baseline','purged_sessions'] else [1.15]
    counts={str(s):max(1,int(round(rounds*s))) for s in scales}
    model=xgb.train(PARAMS,dfit,num_boost_round=max(counts.values()),verbose_eval=False)
    evaluations={}
    for scale,n in counts.items():
        p=model.predict(dvalid,iteration_range=(0,n))
        np.save(OUT/f'{variant}_val_scale{scale}.npy',p)
        evaluations[scale]={'auc':float(roc_auc_score(y[val],p)),'logloss':float(log_loss(y[val],p)),
                            'rounds':n}
    model.save_model(OUT/f'{variant}.ubj')
    record=dict(variant=variant,train_rows=int(fit.sum()),inner_rows=int(inner.sum()),
        rounds=rounds,tune_auc=tune_auc,final=evaluations,seconds=time.monotonic()-start,
        params=PARAMS,n_features=len(X.columns))
    summary.write_text(json.dumps(record,indent=2)); all_results[variant]=record
    log.info('RESULT %s',json.dumps(record))
    del dfit,dvalid,X,model; gc.collect()

reference=np.load(OUT/'purged_sessions_val_scale1.15.npy'); users=meta['user_id'].to_numpy()[val]
comparisons={}
for variant in variants:
    p=np.load(OUT/f'{variant}_val_scale1.15.npy')
    comparisons[variant]=paired_bootstrap(y[val],reference,p,users,n_boot=500,seed=42).as_dict()
    comparisons[variant]['segments']={}
    for name,m in {'cold_item':~pd.Series(meta['item_id'].to_numpy()[val]).isin(meta['item_id'].to_numpy()[train]).to_numpy(),
        'new_user':~pd.Series(users).isin(meta['user_id'].to_numpy()[train]).to_numpy(),
        'empty_history':meta['history_count'].to_numpy()[val]==0}.items():
        comparisons[variant]['segments'][name]={'n':int(m.sum()),'auc':float(roc_auc_score(y[val][m],p[m])),
            'reference_auc':float(roc_auc_score(y[val][m],reference[m]))}
(OUT/'summary.json').write_text(json.dumps({'runs':all_results,'vs_purged_sessions':comparisons},indent=2))
log.info('DONE')
