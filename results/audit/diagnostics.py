"""Focused correctness diagnostics, separate from the original repository."""
from pathlib import Path
import sys, json, dataclasses, logging
import numpy as np
import polars as pl
import torch
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'repository'))
from ctr.config import PathsConfig
from ctr.data.tables import Tables,load_tables
from ctr.features.registry import BuildContext,time_blocks
from ctr.features.context import encode_codes,_relative_price
from ctr.features.similarity import knn_block,_category_centred
from ctr.features import exposure,history,labels
from tests import test_no_lookahead as checks

logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
torch.set_num_threads(2)
out={}
old=pl.Series(['b','d','b']); new=pl.Series(['a','b','d','b'])
out['categorical_code_drift']={'old_raw':old.to_list(),'old_codes':encode_codes(old).tolist(),
    'new_raw':new.to_list(),'new_codes':encode_codes(new).tolist(),
    'message':'Adding a new lexicographically smaller category changes codes for existing values.'}
items=pl.DataFrame({'item_id':['a','b','c'],'category':['bags']*3})
impressions=pl.DataFrame({'item_id':['a','b','c'],'session_id':['s1','s2','s1'],
    'user_id':['u1','u2','u1'],'clicked':[1,0,0],'ts':[0,0,61],
    'day_index':[0,0,0],'split':['train']*3})
vectors=np.eye(3,dtype=np.float32)
t=Tables(impressions,items,pl.DataFrame(),vectors.copy(),vectors.copy())
ctx=BuildContext(t,np.ones(3,bool),np.zeros(3,dtype=int),focus=np.array([2]))
original=knn_block(ctx).columns
changed=dataclasses.replace(t,impressions=impressions.with_columns(pl.Series('clicked',[0,0,0])))
altered=knn_block(dataclasses.replace(ctx,tables=changed)).columns
out['own_session_knn_prior']={c:{'before':float(original[c][2]),'after':float(altered[c][2])}
    for c in original if not np.isclose(original[c][2],altered[c][2],equal_nan=True)}
# The image encoder supplies zero for a missing image. Centering revives it.
vec=np.array([[0,0],[1,0],[0,1]],dtype=np.float32)
centred=_category_centred(vec.copy(),np.zeros(3),torch.device('cpu')).numpy()
out['missing_image_centring']={'raw_zero':vec[0].tolist(),'centred':centred[0].tolist(),
    'norm':float(np.linalg.norm(centred[0])),'self_cosine':float(centred[0]@centred[0])}
paths=PathsConfig(ROOT/'data',ROOT/'work'); tables=load_tables(paths)
stats=tables.impressions.group_by('session_id').agg(
    (pl.col('ts').max()//60-pl.col('ts').min()//60).alias('hours'),pl.len().alias('rows'))
out['sessions_crossing_hour']={'sessions':int(stats.filter(pl.col('hours')>0).height),
    'rows':int(stats.filter(pl.col('hours')>0)['rows'].sum())}
checks._ROW_DEPENDENT=('exposure','history','labels','labels_day')
for cut in [2160,3427]:
    checks.check_future_rows_are_invisible(tables,cut,('train','val'))
out['future_row_tests']={'blocks':list(checks._ROW_DEPENDENT),'cuts':[2160,3427],'passed':True,
    'scope':'catalogue and embeddings held fixed; knn and past_sim full-data test not run on CPU'}
# Test label-feature invariance explicitly for the main block.
hour=tables.impressions['ts'].to_numpy()//60
ys=tables.impressions['clicked'].cast(pl.Float64).to_numpy().copy()
mask=(hour>=38)&~np.isnan(ys); ys[mask]=np.random.default_rng(42).permutation(ys[mask])
changed=dataclasses.replace(tables,impressions=tables.impressions.with_columns(
    pl.Series('clicked',ys).fill_nan(None).cast(pl.UInt8)))
rows=np.flatnonzero(hour==38)
checks._assert_equal(checks._build(tables,'labels',('train',),rows),
    checks._build(changed,'labels',('train',),rows),rows,rows,'labels')
out['future_label_test']={'block':'labels','hour':38,'passed':True}
(ROOT/'evidence'/'diagnostics.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
