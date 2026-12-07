"""Verify official split integrity and corrected tune masks on the supplied data.

This records data/feature invariants, not a model-quality experiment.
"""
import argparse
from pathlib import Path
import numpy as np
import polars as pl
from ctr.config import CATEGORICAL_ATTRIBUTES, PathsConfig
from ctr.features.assemble import load_matrix, mode_masks, feature_signature
from ctr.provenance import read_json, write_json, runtime_versions


def verify(paths, out):
    blocks = ('context', 'labels', 'exposure', 'history')
    matrix = load_matrix(paths, 'tune', blocks)
    meta = matrix.meta
    labelled, fit, valid = mode_masks(meta, 'tune')
    initial = ((meta['split'] == 'train') & (meta['ts'] < 2400)).to_numpy()
    crossing = meta.filter(pl.Series(initial & ~fit))['session_id'].n_unique()
    assert np.array_equal(labelled, fit)
    assert not (fit & valid).any()
    assert not set(meta.filter(pl.Series(fit))['session_id']) & set(meta.filter(pl.Series(valid))['session_id'])
    frame = pl.read_parquet(paths.cache_dir / 'impressions.parquet')
    overlaps = {}
    for key in ('row_id', 'request_id', 'session_id'):
        sets = {split: set(frame.filter(pl.col('split') == split)[key]) for split in ('train', 'val', 'test')}
        overlaps[key] = {f'{a}/{b}': len(sets[a] & sets[b]) for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]}
        assert not any(overlaps[key].values())
    assert frame['row_id'].n_unique() == frame.height
    # Persisting a vocabulary must not recode this fixed catalogue.
    for column in CATEGORICAL_ATTRIBUTES:
        values = frame[column].cast(pl.String)
        if column == 'condition_clothing':
            values = values.str.strip_chars('"')
        previous = (values.rank(method='dense').cast(pl.Int64) - 1).fill_null(-1).to_numpy()
        np.testing.assert_array_equal(matrix.X[column], previous)
    record = {'scope': 'data and feature invariants; no quality claim', 'rows': frame.height,
              'split_rows': dict(frame['split'].value_counts().iter_rows()),
              'tune_cut': 2400, 'original_fit_rows': int(initial.sum()), 'fit_rows': int(fit.sum()),
              'valid_rows': int(valid.sum()), 'purged_rows': int((initial & ~fit).sum()),
              'purged_sessions': crossing, 'label_sources_equal_fit': True,
              'official_split_overlaps': overlaps, 'fixed_catalogue_codes_unchanged': True,
              'n_features': matrix.X.shape[1], 'feature_signature': feature_signature(paths, 'tune', blocks),
              'raw_sha256': read_json(paths.cache_dir / 'manifest.json')['raw'], 'runtime': runtime_versions()}
    write_json(out, record)
    print(record)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', required=True, type=Path)
    p.add_argument('--work-dir', default=Path('work'), type=Path)
    p.add_argument('--out', default=Path('results/verification/dataset.json'), type=Path)
    a = p.parse_args()
    verify(PathsConfig(a.data_dir, a.work_dir), a.out)
