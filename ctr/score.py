"""Apply published weights to the original four raw parquet files, without fitting.

Feature extraction is deliberately on CPU, as in this release. Only the exact
assignment snapshot is supported; new-event production scoring is out of scope.
"""
import os
# Set before importing torch indirectly through the model/feature registries.
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse
from pathlib import Path
import numpy as np
import polars as pl
from ctr.config import PathsConfig
from ctr.data.tables import load_tables
from ctr.features.assemble import load_matrix
from ctr.models.base import ModelData
from ctr.models.loading import load_model
from ctr.provenance import PIPELINE_VERSION, digest_file, feature_code_digest, raw_manifest, read_json
from ctr.submit import _logit, _calibrate, family_blend, write_submission


def score(paths, weights, out, template=None):
    manifest=read_json(weights/'manifest.json')
    if not manifest or manifest.get('kind')!='official_snapshot_weights' or manifest.get('format_version')!=1:
        raise ValueError('Unsupported weights package')
    if manifest['pipeline_version']!=PIPELINE_VERSION or manifest['feature_code_sha256']!=feature_code_digest():
        raise ValueError('Use the feature code version distributed with these weights')
    if raw_manifest(paths)!=manifest['raw_sha256']:
        raise ValueError('Raw files differ from the trained official snapshot')
    for name,expected in manifest['files'].items():
        f=(weights/name).resolve()
        if not f.is_relative_to(weights.resolve()) or digest_file(f)!=expected:
            raise ValueError(f'Checkpoint checksum mismatch: {name}')
    logits={};matrices={};tables=None;ids=None
    for run in manifest['runs']:
        if Path(run).name!=run or run in ('.','..'):raise ValueError('Invalid run name')
        directory=weights/'models'/run;r=read_json(directory/'result.json')
        key=(tuple(r['blocks']),tuple(r.get('drop',[])))
        if key not in matrices:
            matrices[key]=load_matrix(paths,manifest['mode'],*key)
        matrix=matrices[key]
        for block in r['blocks']:
            state=directory/'feature_state'
            if read_json(state/(block+'.state.json'))!=read_json(paths.feature_dir/manifest['mode']/(block+'.state.json')):
                raise ValueError(f'{block}: preprocessing state differs from training')
            if read_json(state/(block+'.schema.json'))['columns']!=read_json(paths.feature_dir/manifest['mode']/(block+'.manifest.json'))['columns']:
                raise ValueError(f'{block}: feature order differs from training')
        mask=(matrix.meta['split']==manifest['split']).to_numpy()
        current_ids=matrix.meta.filter(pl.Series(mask))['row_id']
        if ids is not None and not ids.equals(current_ids):raise ValueError('row_id mismatch')
        ids=current_ids
        model=load_model(directory,r,device='cpu')
        if model.needs_tables:
            from ctr.models.neural.data import ItemStore
            tables=tables or load_tables(paths)
        data=ModelData(matrix.X.loc[mask].reset_index(drop=True),None,matrix.categorical,np.flatnonzero(mask),tables)
        if model.needs_tables:model.store=ItemStore.build(data,model.device)
        values=model.predict(data)
        if values.shape!=(len(ids),) or not np.isfinite(values).all() or ((values<0)|(values>1)).any():
            raise ValueError(f'{run}: invalid probabilities')
        logits[run]=_logit(values)
        print(f'Scored {run}: {len(values)} rows',flush=True)
    values=_calibrate(family_blend(logits),*manifest['platt'])
    out.parent.mkdir(parents=True,exist_ok=True)
    write_submission(template or paths.data_dir/(manifest['split']+'.parquet'),ids.to_list(),values,out)
    return values


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--weights',type=Path,required=True)
    p.add_argument('--work-dir',type=Path,default=Path('work/inference'))
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--template',type=Path)
    a=p.parse_args();score(PathsConfig(a.data_dir,a.work_dir),a.weights,a.out,a.template)


if __name__=='__main__':main()
