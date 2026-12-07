"""Export weights and frozen scoring inputs for the official dataset snapshot.

This is an offline competition bundle, not a feature service for new events.
Derived input features are private dataset material: do not upload them to Git.
"""
import argparse
import json
import shutil
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl

from ctr.config import PathsConfig
from ctr.data.tables import load_tables
from ctr.features.assemble import load_matrix, feature_signature
from ctr.models.base import ModelData
from ctr.submit import prediction_manifest
from ctr.models.loading import load_model
from ctr.provenance import PIPELINE_VERSION, digest_file, digest_json, read_json, write_json

MODEL_FILES = {'xgboost': ('model.xgb.json', 'categories.npz'),
               'neural': ('model.pt',), 'logreg': ('model.joblib',),
               'column': ('model.column.json',), 'lightgbm': ('model.lgb.txt',),
               'catboost': ('model.cbm',)}


def export_bundle(paths, runs, mode, calibration, out):
    if mode not in ('train', 'train_val'):
        raise ValueError('Bundle supports train→val or train_val→test')
    if not runs or len(set(runs)) != len(runs):
        raise ValueError('Runs must be nonempty and unique')
    if out.exists():
        raise FileExistsError(f'{out} already exists; choose a new bundle directory')
    report = read_json(calibration)
    key = 'val_runs' if mode == 'train' else 'test_runs'
    if not report or set(report.get(key, [])) != set(runs):
        raise ValueError('Calibration must come from the same ensemble members')
    if report.get('prediction_manifests', {}).get(mode) != prediction_manifest(paths, mode, runs):
        raise ValueError('Calibration inputs changed or lack provenance; rerun ctr.submit')
    split, pred_name = ('val', 'val_pred.npy') if mode == 'train' else ('test', 'test_pred.npy')
    out.parent.mkdir(parents=True, exist_ok=True)
    # Never leave a partial directory looking like a ready model bundle.
    with tempfile.TemporaryDirectory(prefix='bundle-', dir=out.parent) as temp:
        dest = Path(temp) / 'ready'
        dest.mkdir()
        members, matrices = [], {}
        expected_ids = None
        tables = None
        for run in runs:
            if Path(run).name != run or run in ('.', '..'):
                raise ValueError('Run name must be a directory basename')
            source = paths.run_dir / mode / run
            result = read_json(source / 'result.json')
            if not result or 'feature_signature' not in result or 'model_config' not in result:
                raise ValueError(f'{run}: missing current provenance/checkpoint; retrain this run')
            matrix_key = digest_json([result['blocks'], result.get('drop', [])])
            if matrix_key not in matrices:
                matrices[matrix_key] = load_matrix(paths, mode, result['blocks'], tuple(result.get('drop', [])))
            matrix = matrices[matrix_key]
            current = feature_signature(paths, mode, result['blocks'], result.get('drop', []))
            if current != result['feature_signature']:
                raise ValueError(f'{run}: feature provenance changed since training; retrain')
            mask = (matrix.meta['split'] == split).to_numpy()
            ids = matrix.meta.filter(pl.Series(mask))['row_id']
            recorded = pl.read_parquet(source / f'{split}_rows.parquet')['row_id']
            if not ids.equals(recorded) or (expected_ids is not None and not ids.equals(expected_ids)):
                raise ValueError(f'{run}: prediction row_id mismatch')
            expected_ids = ids
            member_dir = dest / 'models' / run
            member_dir.mkdir(parents=True)
            for name in (*MODEL_FILES[result['model']], 'result.json'):
                shutil.copy2(source / name, member_dir / name)
            # Persist the exact raw vocabularies/top elements fitted for this snapshot.
            states = member_dir / 'feature_state'
            states.mkdir()
            for block in result['blocks']:
                for suffix in ('.state.json', '.manifest.json'):
                    shutil.copy2(paths.feature_dir / mode / (block + suffix), states / (block + suffix))
            X = matrix.X.loc[mask].reset_index(drop=True)
            model = load_model(member_dir, result)
            entry = {'run': run, 'model': result['model'], 'categorical': matrix.categorical,
                     'columns': list(X.columns), 'feature_signature': current}
            if result['model'] == 'neural':
                import torch
                from ctr.models.neural.data import ItemStore
                tables = tables or load_tables(paths)
                data = ModelData(X, None, matrix.categorical, np.flatnonzero(mask), tables)
                model.store = ItemStore.build(data, model.device)
                batch = model.preprocessor.transform(data, model.device)
                batch_path = member_dir / 'batch.npz'
                np.savez_compressed(batch_path, **{n: getattr(batch, n).cpu().numpy()
                                    for n in batch.__dataclass_fields__})
                store_path = dest / 'item_store.npz'
                if not store_path.exists():
                    np.savez_compressed(store_path, **{n: getattr(model.store, n).cpu().numpy()
                                        for n in model.store.__dataclass_fields__})
                values = model._predict_batch(batch)
                entry['batch'] = str(batch_path.relative_to(dest))
            else:
                feature_path = dest / 'features' / f'{matrix_key}.parquet'
                feature_path.parent.mkdir(exist_ok=True)
                if not feature_path.exists():
                    pl.from_pandas(X).write_parquet(feature_path)
                values = model.predict(ModelData(X, None, matrix.categorical, np.flatnonzero(mask)))
                entry['features'] = str(feature_path.relative_to(dest))
            original = np.load(source / pred_name, allow_pickle=False)
            if values.shape != original.shape:
                raise ValueError(f'{run}: restored prediction shape mismatch')
            error = float(np.max(np.abs(values - original)))
            tolerance = 2e-6 if result['model'] == 'neural' else 1e-7
            if values.shape != original.shape or not np.isfinite(values).all() or error > tolerance:
                raise ValueError(f'{run}: restored predictions differ (max abs error {error})')
            entry['restore_max_abs_error'] = error
            members.append(entry)
        pl.DataFrame({'row_id': expected_ids}).write_parquet(dest / 'rows.parquet')
        manifest = {'format_version': 1, 'pipeline_version': PIPELINE_VERSION,
                    'scope': 'frozen_official_dataset_scoring_inputs', 'split': split,
                    'rows': len(expected_ids), 'members': members, 'platt': report['platt'],
                    'source_raw_sha256': read_json(paths.cache_dir / 'manifest.json')['raw'],
                    'runtime': {p: version(p) for p in ('numpy', 'pandas', 'polars', 'scikit-learn', 'xgboost', 'torch')},
                    'python': sys.version, 'calibration_report': report,
                    'files': {str(p.relative_to(dest)): digest_file(p) for p in dest.rglob('*') if p.is_file()}}
        write_json(dest / 'manifest.json', manifest)
        shutil.move(str(dest), str(out))
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, default=Path('work'))
    p.add_argument('--runs', nargs='+', required=True)
    p.add_argument('--mode', choices=['train', 'train_val'], default='train_val')
    p.add_argument('--calibration', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    export_bundle(PathsConfig(a.data_dir, a.work_dir), a.runs, a.mode, a.calibration, a.out)


if __name__ == '__main__':
    main()
