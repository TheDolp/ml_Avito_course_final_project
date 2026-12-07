"""Score a trusted frozen dataset bundle in a fresh process, without training.

python -m ctr.predict --bundle work/bundle --out predictions.csv
An optional CSV/parquet template may reorder the same row_id set.
"""
import argparse
from pathlib import Path
import numpy as np
import polars as pl
from ctr.models.base import ModelData
from ctr.models.loading import load_model
from ctr.artifacts import digest_file, read_json, write_submission, check_reference
from ctr.submit import family_blend, _logit, _calibrate


def predict_bundle(bundle, out, template=None, device='cpu', reference=None):
    manifest = read_json(bundle / 'manifest.json')
    if not manifest or manifest.get('format_version') != 1:
        raise ValueError('Missing or unsupported bundle manifest')
    for name, checksum in manifest['files'].items():
        path = (bundle / name).resolve()
        if not path.is_relative_to(bundle.resolve()) or not path.is_file() or digest_file(path) != checksum:
            raise ValueError(f'Bundle checksum/path mismatch: {name}')
    ids = pl.read_parquet(bundle / 'rows.parquet')['row_id']
    if ids.n_unique() != len(ids) or len(ids) != manifest['rows']:
        raise ValueError('Bundle row_id values must be unique and match manifest')
    names = [entry['run'] for entry in manifest['members']]
    if not names or len(set(names)) != len(names):
        raise ValueError('Bundle members must be nonempty and unique')
    if not np.isfinite(manifest['platt']).all() or len(manifest['platt']) != 2:
        raise ValueError('Invalid calibration parameters')
    logits = {}
    store = None
    for entry in manifest['members']:
        directory = bundle / 'models' / entry['run']
        model = load_model(directory, read_json(directory / 'result.json'), device)
        if entry['model'] == 'neural':
            import torch
            from ctr.models.neural.data import Batch, ItemStore
            if store is None:
                with np.load(bundle / 'item_store.npz', allow_pickle=False) as f:
                    store = ItemStore(**{n: torch.from_numpy(f[n]).to(device) for n in ItemStore.__dataclass_fields__})
            model.store = store
            with np.load(bundle / entry['batch'], allow_pickle=False) as f:
                batch = Batch(**{n: torch.from_numpy(f[n]).to(device) for n in Batch.__dataclass_fields__})
            values = model._predict_batch(batch)
        else:
            X = pl.read_parquet(bundle / entry['features']).to_pandas()
            if X.columns.tolist() != entry['columns'] or len(X) != len(ids):
                raise ValueError('Frozen feature schema mismatch')
            values = model.predict(ModelData(X, None, entry['categorical'], np.arange(len(X))))
        if values.shape != (len(ids),) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError('Invalid member probabilities')
        logits[entry['run']] = _logit(values)
    probabilities = _calibrate(family_blend(logits), *manifest['platt'])
    if reference is not None:
        check_reference(ids, probabilities, reference)
    out.parent.mkdir(parents=True, exist_ok=True)
    write_submission(template or bundle / 'rows.parquet', ids.to_list(), probabilities, out)
    return probabilities


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--bundle', required=True, type=Path)
    p.add_argument('--template', type=Path)
    p.add_argument('--out', required=True, type=Path)
    p.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    p.add_argument('--reference', type=Path, help='Fail if predictions disagree with the original CSV')
    a = p.parse_args()
    predict_bundle(a.bundle, a.out, a.template, a.device, a.reference)


if __name__ == '__main__':
    main()
