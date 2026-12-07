"""Regression checks for the audit fixes; synthetic data, not quality estimates."""
import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from ctr.config import CATEGORICAL_ATTRIBUTES, ExperimentConfig, ModelConfig, PathsConfig
from ctr.data.prepare import ensure_tables
from ctr.data.tables import Tables, load_tables
from ctr.features.assemble import load_matrix, mode_masks, purged_temporal_masks
from ctr.features.context import encode_codes, _multi_hot
from ctr.features.registry import BuildContext
from ctr.features.similarity import knn_block, _pca
from ctr.provenance import digest_file, read_json
from ctr.submit import evaluate_calibration, write_submission


@pytest.fixture
def dataset(tmp_path):
    """Small but structurally complete public-task schema, including item history."""
    root = tmp_path / 'raw'
    root.mkdir()
    rng = np.random.default_rng(42)
    attrs = []
    for i in range(12):
        a = {c: str(i % 3) for c in CATEGORICAL_ATTRIBUTES}
        a.update(category=['bags', 'chairs', 'lighting', 'sneakers'][i % 4],
                 price=float(20 + i * 5), image_count=i % 4, delivery_available=bool(i % 2),
                 seller_rating=4.5, seller_reviews=i * 3, seller_is_pro=False, has_image=True,
                 materials='[cotton,leather]' if i % 2 else '[cotton]', season='[summer]')
        attrs.append(a)
    offset = 0
    for split, n, start in [('train', 192, 2300), ('val', 64, 2880), ('test', 64, 4320)]:
        rows = []
        for j in range(n):
            i, t = (offset + j) % 12, start + j
            u = j % 24
            h = (u + 1) % 12
            row = dict(row_id=f'r{offset+j}', user_id=f'u{u}', request_id=f'q{offset+j}',
                       session_id=f'{split}-s{j//7}', item_id=f'i{i}', day_index=t // 1440,
                       hour=t % 1440 // 60, minute=t % 60, history_count=1, **attrs[i],
                       history=[dict(recency_rank=1, hours_before_training=2., item_id=f'i{h}', **attrs[h])])
            if split != 'test':
                row['clicked'] = int(j % 3 == 0 or j % 7 == 0)
            rows.append(row)
        frame = pl.DataFrame(rows)
        if split != 'test':
            frame = frame.with_columns(pl.col('clicked').cast(pl.UInt8))
        frame.write_parquet(root / f'{split}.parquet')
        offset += n
    def vectors(width):
        x = rng.normal(size=(12, width)).astype(np.float32)
        return (x / np.linalg.norm(x, axis=1, keepdims=True)).tolist()
    pl.DataFrame({'item_id': [f'i{i}' for i in range(12)],
                  'text_embedding': vectors(384), 'image_embedding': vectors(512)}).write_parquet(root / 'item_embeddings.parquet')
    return PathsConfig(root, tmp_path / 'work')


def test_purge_removes_crossing_sessions_from_fit_and_label_sources():
    f = pl.DataFrame({'split': ['train'] * 5 + ['val'], 'ts': [2398, 2399, 2400, 2401, 2000, 2880],
                      'session_id': ['cross', 'left', 'cross', 'right', 'other', 'official-val']})
    labelled, fit, valid = mode_masks(f, 'tune')
    assert fit.tolist() == [False, True, False, False, True, False]
    np.testing.assert_array_equal(labelled, fit)
    assert valid.tolist() == [False, False, True, True, False, False]
    # The provided train/val split itself is unchanged.
    _, official_fit, official_valid = mode_masks(f, 'train')
    assert official_fit.sum() == 5 and official_valid.sum() == 1


def test_knn_is_invariant_to_own_session_earlier_label():
    f = pl.DataFrame({'item_id': ['a', 'b', 'c'], 'session_id': ['same', 'other', 'same'],
                      'ts': [0, 0, 60], 'clicked': [1, 0, 0]})
    items = pl.DataFrame({'item_id': ['a', 'b', 'c'], 'category': ['bags'] * 3})
    vec = np.array([[1., 0.], [0., 1.], [1., 1.]], dtype=np.float32)
    tables = Tables(f, items, pl.DataFrame(), vec, vec.copy())
    def build(t, labelled):
        return knn_block(BuildContext(t, labelled, np.zeros(3))).columns
    labelled = np.array([True, True, False])
    before = build(tables, labelled)
    after = build(dataclasses.replace(tables, impressions=f.with_columns(pl.lit(0).alias('clicked'))), labelled)
    for c in before:
        np.testing.assert_allclose(before[c][2], after[c][2], equal_nan=True)
    assert before['knn_text50_ctr'][2] == 0
    # If only the current session supplied history, the fixed fallback has no labels.
    only_own = build(tables, np.array([True, False, False]))
    assert np.isclose(only_own['knn_text50_ctr'][2], .095)


def test_frozen_vocabulary_oov_multihot_ties_and_pca():
    old = pl.Series('category', ['b', 'd', None])
    np.testing.assert_array_equal(encode_codes(old, ['b', 'd']), [0, 1, -1])
    np.testing.assert_array_equal(encode_codes(pl.Series(['a', 'd', 'b', None]), ['b', 'd']), [-1, 1, 0, -1])
    vals = pl.Series('materials', [f'[m{i:02}]' for i in range(25)])
    assert list(_multi_hot(vals, 'm')) == list(_multi_hot(vals.reverse(), 'm'))
    matrix = np.random.default_rng(0).normal(size=(30, 8)).astype(np.float32)
    reduced, state = _pca(matrix, 3, return_state=True)
    restored = (matrix - np.asarray(state['mean'])) @ np.asarray(state['basis'])
    np.testing.assert_allclose(reduced, restored, rtol=1e-5, atol=1e-6)


def test_cache_rebuilds_after_data_code_row_order_and_feature_changes(dataset, monkeypatch):
    from ctr.data import prepare
    m = load_matrix(dataset, 'train', ['context'])
    feature = dataset.feature_dir / 'train/context.parquet'
    original = digest_file(feature)
    pl.read_parquet(feature).with_columns(pl.lit(-999.).alias('price')).write_parquet(feature)
    rebuilt = load_matrix(dataset, 'train', ['context'])
    assert digest_file(feature) == original
    np.testing.assert_allclose(m.X.price, rebuilt.X.price)
    # Reordering source rows must invalidate the cache and preserve value/id alignment.
    path = dataset.data_dir / 'train.parquet'
    f = pl.read_parquet(path).reverse().with_columns((pl.col('price') + 1).alias('price'))
    f.write_parquet(path)
    changed = load_matrix(dataset, 'train', ['context'])
    assert changed.meta['row_id'][0] == f['row_id'][0]
    assert changed.X.price.iloc[0] == f['price'][0]
    old_manifest = read_json(dataset.cache_dir / 'manifest.json')
    monkeypatch.setattr(prepare, 'feature_code_digest', lambda: 'new-feature-code')
    new_manifest = ensure_tables(dataset)
    assert old_manifest['code'] != new_manifest['code']
    assert new_manifest['code'] == 'new-feature-code'


def test_calibration_purges_crossing_sessions_and_invalid_csv(tmp_path):
    n = 30
    sessions = [str(i) for i in range(n)]
    sessions[0] = sessions[20] = 'cross'
    f = pl.DataFrame({'ts': list(range(n)), 'session_id': sessions, 'clicked': [i % 2 for i in range(n)]})
    report = evaluate_calibration(f, np.linspace(-2., 2., n))
    assert report['purged_fit_rows'] == 1
    assert report['fit_rows'] == 13 and report['evaluation_rows'] == 16
    template = tmp_path / 'template.csv'
    pl.DataFrame({'row_id': ['a', 'b']}).write_csv(template)
    for ids, p in [(['a', 'a'], [0., .1]), (['a', 'b'], [np.nan, .1]),
                   (['a', 'b'], [0., 1.1]), (['a', 'x'], [0., .1])]:
        with pytest.raises(ValueError):
            write_submission(template, ids, np.asarray(p), tmp_path / 'out.csv')


def test_weights_bundle_roundtrip_fresh_process_and_stale_rejection(dataset, tmp_path):
    """Train existing XGB/TabM/DCN, submit, export, then score with no raw data access."""
    import torch
    from ctr.train import run_experiment
    from ctr.bundle import export_bundle
    from ctr.predict import predict_bundle
    configs = [ExperimentConfig('smoke_xgb', ModelConfig('xgboost',
        {'device': 'cpu', 'nthread': 2, 'min_child_weight': 1, 'max_depth': 2}, num_rounds=4, early_stopping=2), ('context',))]
    for arch in ['tabm', 'dcn']:
        configs.append(ExperimentConfig(f'smoke_{arch}', ModelConfig('neural',
            {'arch': arch, 'batch_size': 32, 'epochs': 1, 'bins': 4, 'min_count': 1,
             'id_min_count': 1, 'hidden': [16, 8], 'members': 2, 'emb_dim': 2, 'ple_width': 2,
             'content_dim': 4, 'cross_layers': 1, 'cross_rank': 4, 'evals_per_epoch': 1,
             'use_history': True}, num_rounds=4), ('context',)))
    for mode in ['train', 'train_val']:
        for cfg in configs:
            run_experiment(dataset, cfg, mode, rounds=4)
    names = [c.name for c in configs]
    submission = tmp_path / 'submission'
    subprocess.run([sys.executable, '-m', 'ctr.submit', '--data-dir', str(dataset.data_dir),
                    '--work-dir', str(dataset.work_dir), '--val-runs', *names, '--test-runs', *names,
                    '--out', str(submission)], check=True, capture_output=True, text=True)
    for mode, split, reference in [('train', 'val', 'val_predictions.csv'), ('train_val', 'test', 'sample_submission.csv')]:
        from ctr.weights import export_weights
        package = tmp_path / f'weights-{split}'
        export_weights(dataset, names, mode, submission / 'submission.json', package)
        raw_out = tmp_path / f'raw-{split}.csv'
        subprocess.run([sys.executable, '-m', 'ctr.score', '--weights', str(package),
                        '--data-dir', str(dataset.data_dir), '--work-dir', str(tmp_path / 'fresh-features'),
                        '--out', str(raw_out)], check=True, capture_output=True, text=True)
        assert pl.read_csv(raw_out).equals(pl.read_csv(submission / reference))
        bundle = tmp_path / f'bundle-{split}'
        export_bundle(dataset, names, mode, submission / 'submission.json', bundle)
        out = tmp_path / f'fresh-{split}.csv'
        env = {**os.environ, 'OMP_NUM_THREADS': '2'}
        # New process receives only the bundle and output path; no data-dir/work-dir.
        subprocess.run([sys.executable, '-m', 'ctr.predict', '--bundle', str(bundle), '--out', str(out)],
                        check=True, capture_output=True, text=True, env=env)
        assert pl.read_csv(out).equals(pl.read_csv(submission / reference))
        template = tmp_path / f'reversed-{split}.csv'
        pl.read_csv(out).reverse().select('row_id').write_csv(template)
        predict_bundle(bundle, tmp_path / 'ordered.csv', template)
        assert pl.read_csv(tmp_path / 'ordered.csv').equals(pl.read_csv(out).reverse())
        features = next((bundle / 'features').glob('*.parquet'))
        features.write_bytes(features.read_bytes() + b'corrupt')
        with pytest.raises(ValueError, match='checksum'):
            predict_bundle(bundle, tmp_path / 'invalid.csv')
    runfile = dataset.run_dir / 'train' / names[0] / 'val_pred.npy'
    np.save(runfile, np.zeros(64))
    with pytest.raises(ValueError, match='Calibration inputs changed'):
        export_bundle(dataset, names, 'train', submission / 'submission.json', tmp_path / 'stale')


def test_reports_reject_shuffled_validation_rows(tmp_path):
    from ctr.report import load_validation_prediction
    paths = PathsConfig(tmp_path, tmp_path / 'work')
    paths.cache_dir.mkdir(parents=True)
    pl.DataFrame({'split': ['val', 'val'], 'row_id': ['a', 'b']}).write_parquet(paths.cache_dir / 'impressions.parquet')
    run = paths.run_dir / 'train' / 'demo'
    run.mkdir(parents=True)
    pl.DataFrame({'row_id': ['b', 'a']}).write_parquet(run / 'val_rows.parquet')
    np.save(run / 'val_pred.npy', np.array([.2, .8]))
    with pytest.raises(ValueError, match='row_id/order'):
        load_validation_prediction(paths, 'demo')


def test_optuna_persists_trials_and_resumes_same_study(dataset, monkeypatch):
    from ctr.experiments import EXPERIMENTS
    from ctr.tune import tune_xgboost
    monkeypatch.setitem(EXPERIMENTS, 'smoke_tune', ExperimentConfig(
        'smoke_tune', ModelConfig('xgboost'), ('context',)))
    first = tune_xgboost(dataset, 'smoke_tune', trials=1)
    second = tune_xgboost(dataset, 'smoke_tune', trials=1)
    assert first['study_name'] == second['study_name']
    assert first['trials'] == 1 and second['trials'] == 2
    saved = read_json(dataset.run_dir / 'tune/smoke_tune_xgb.json')
    assert saved['params'] == second['params']
    assert (dataset.run_dir / 'tune/studies.sqlite3').is_file()
    assert pl.read_csv(dataset.run_dir / 'tune/smoke_tune_trials.csv').height == 2
