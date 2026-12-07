"""Compare a newly trained final submission with the published original CSV."""
import argparse
import json
from pathlib import Path
import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score, log_loss, brier_score_loss
from ctr.evaluation import paired_bootstrap
from ctr.provenance import digest_file, write_json


def align(path,ids):
    f=pl.read_csv(path)
    if f.columns!=['row_id','click_probability'] or f['row_id'].n_unique()!=f.height:
        raise ValueError(f'{path}: wrong columns or duplicate IDs')
    p=pl.DataFrame({'row_id':ids}).join(f,on='row_id',how='left',maintain_order='left')
    if p.height!=f.height or p['click_probability'].null_count():raise ValueError('Missing/extra IDs')
    values=p['click_probability'].to_numpy()
    if not np.isfinite(values).all() or ((values<0)|(values>1)).any():raise ValueError('Invalid probabilities')
    return values


def metrics(y,p):
    return {'auc':float(roc_auc_score(y,p)), 'logloss':float(log_loss(y,p)),
            'brier':float(brier_score_loss(y,p)),'mean_probability':float(p.mean())}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--baseline',type=Path,required=True)
    p.add_argument('--candidate',type=Path,required=True)
    p.add_argument('--work-dir',type=Path,default=Path('work'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--bootstrap',type=int,default=500)
    a=p.parse_args()
    val=pl.read_parquet(a.data_dir/'val.parquet',columns=['row_id','clicked','user_id','item_id','category','history_count'])
    train=pl.read_parquet(a.data_dir/'train.parquet',columns=['user_id','item_id'])
    y=val['clicked'].to_numpy().astype(np.float64)
    old,new=align(a.baseline,val['row_id']),align(a.candidate,val['row_id'])
    reference=metrics(y,old);candidate=metrics(y,new)
    masks={'cold_item':~val['item_id'].is_in(train['item_id'].unique().implode()).to_numpy(),
           'new_user':~val['user_id'].is_in(train['user_id'].unique().implode()).to_numpy(),
           'empty_history':(val['history_count']==0).to_numpy()}
    for category in sorted(val['category'].unique()):masks['category_'+category]=(val['category']==category).to_numpy()
    segments={k:{'rows':int(m.sum()),'baseline':metrics(y[m],old[m]),'candidate':metrics(y[m],new[m])}
              for k,m in masks.items() if len(np.unique(y[m]))==2}
    runs={}
    for mode in ['train','train_val']:
        runs[mode]={}
        for name in ['x_xgb','x_tabm','x_dcn']:
            for suffix in ['', '_seed1','_seed2']:
                r=json.loads((a.work_dir/'runs'/mode/(name+suffix)/'result.json').read_text())
                runs[mode][name+suffix]={k:r[k] for k in ['val_auc','minutes','best_iteration','model_config','feature_signature','runtime'] if k in r}
    result={'comparison':'corrected full ensemble vs published original GPU predictions',
            'baseline_commit':'5a29cb01156035084985e066046279a17dbab8ce',
            'rows':len(y),'ctr':float(y.mean()),'baseline':reference,'candidate':candidate,
            'delta':{k:candidate[k]-reference[k] for k in ['auc','logloss','brier']},
            'paired_auc_bootstrap':paired_bootstrap(y,old,new,val['user_id'].to_numpy(),n_boot=a.bootstrap,seed=42).as_dict(),
            'bootstrap_unit':'user_id; paired Poisson bootstrap','bootstrap_repetitions':a.bootstrap,
            'segments':segments,'runs':runs,'sha256':{'baseline_csv':digest_file(a.baseline),'candidate_csv':digest_file(a.candidate),
                                                     'val_parquet':digest_file(a.data_dir/'val.parquet')},
            'limitations':['Official val was used for early stopping and historical model selection; not an untouched test.',
                           'Both submission calibrators fit full val; logloss/Brier are in-sample for calibration.',
                           'Original runs used CUDA; corrected runs use CPU XGBoost and MPS neural. Delta does not isolate a causal KNN effect.',
                           'Test labels are unavailable; test quality cannot be measured.']}
    write_json(a.out,result)
    print(json.dumps({k:result[k] for k in ['baseline','candidate','delta','paired_auc_bootstrap']},indent=2))


if __name__=='__main__':main()
