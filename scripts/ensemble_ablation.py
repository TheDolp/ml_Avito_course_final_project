"""Predeclared ensemble-size comparisons using completed validation runs only."""
import argparse
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import log_loss, roc_auc_score

from ctr.config import PathsConfig
from ctr.evaluation import paired_bootstrap
from ctr.provenance import digest_file, read_json, write_json
from ctr.submit import _calibrate, blend_logits, prediction_manifest


FAMILIES = ['x_xgb', 'x_tabm', 'x_dcn']


def members(families, seeds=3):
    return [family + suffix for family in families
            for suffix in ['', '_seed1', '_seed2'][:seeds]]


VARIANTS = {
    'xgb_1': members(['x_xgb'], 1),
    'tabm_1': members(['x_tabm'], 1),
    'dcn_1': members(['x_dcn'], 1),
    'xgb_dcn_2': members(['x_xgb', 'x_dcn'], 1),
    'three_families_3': members(FAMILIES, 1),
    'xgb_3': members(['x_xgb']),
    'tabm_3': members(['x_tabm']),
    'dcn_3': members(['x_dcn']),
    'without_dcn_6': members(['x_xgb', 'x_tabm']),
    'without_tabm_6': members(['x_xgb', 'x_dcn']),
    'without_xgb_6': members(['x_tabm', 'x_dcn']),
    'full_9': members(FAMILIES),
}
VARIANTS.update({family.removeprefix('x_') + '_seed' + str(seed): [family + '_seed' + str(seed)]
                 for family in FAMILIES for seed in [1, 2]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--work-dir', type=Path, default=Path('work'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--bootstrap', type=int, default=500)
    a = parser.parse_args()
    paths = PathsConfig(a.data_dir, a.work_dir)
    # Prediction keys are in prepared-table order, which need not be raw order.
    ids = pl.read_parquet(paths.run_dir / 'train/x_xgb/val_rows.parquet')['row_id']
    raw = pl.read_parquet(a.data_dir / 'val.parquet', columns=['row_id', 'clicked', 'user_id'])
    if ids.n_unique() != len(ids) or set(ids) != set(raw['row_id']):
        raise ValueError('Validation row IDs differ from the official split')
    meta = pl.DataFrame({'row_id': ids}).join(raw, on='row_id', how='left', maintain_order='left')
    y = meta['clicked'].to_numpy().astype(np.float64)
    groups = meta['user_id'].to_numpy()
    # Validate all run provenance/keys once; calculate all subsets from the same scores.
    scores = {run: blend_logits(paths, 'val', [run], ids) for run in VARIANTS['full_9']}
    from ctr.submit import family_blend
    blends = {name: family_blend({run: scores[run] for run in runs})
              for name, runs in VARIANTS.items()}
    results = {}
    for name, runs in VARIANTS.items():
        checkpoint_bytes = sum(sum(f.stat().st_size for f in (paths.run_dir / 'train' / run).glob('model.*'))
                               for run in runs)
        minutes = sum(read_json(paths.run_dir / 'train' / run / 'result.json')['minutes'] for run in runs)
        results[name] = {
            'members': runs, 'n_models': len(runs),
            'auc': float(roc_auc_score(y, blends[name])),
            'raw_logloss': float(log_loss(y, _calibrate(blends[name], 1, 0))),
            'delta_vs_full': float(roc_auc_score(y, blends[name]) - roc_auc_score(y, blends['full_9'])),
            'checkpoint_bytes': checkpoint_bytes, 'sum_train_minutes': minutes,
        }
        if name != 'full_9':
            results[name]['paired_auc_bootstrap_vs_full'] = paired_bootstrap(
                y, blends['full_9'], blends[name], groups, n_boot=a.bootstrap, seed=42).as_dict()
        print(name, results[name]['auc'], results[name]['delta_vs_full'], flush=True)
    seed_summary = {}
    for family in FAMILIES:
        values = [float(roc_auc_score(y, scores[run])) for run in members([family])]
        seed_summary[family] = {'seeds': [42, 1, 2], 'individual_auc': values,
                                'mean_auc': float(np.mean(values)),
                                'sample_std_auc': float(np.std(values, ddof=1)),
                                'min_auc': min(values), 'max_auc': max(values),
                                'three_seed_auc': results[family.removeprefix('x_') + '_3']['auc']}
    write_json(a.out, {
        'variants': results, 'rows': len(y), 'bootstrap_repetitions': a.bootstrap,
        'seed_summary': seed_summary,
        'bootstrap_unit': 'user_id; paired Poisson bootstrap',
        'prediction_manifest': prediction_manifest(paths, 'train', VARIANTS['full_9']),
        'val_parquet_sha256': digest_file(a.data_dir / 'val.parquet'),
        'limitations': [
            'All subsets were specified before new validation results; no best-subset search.',
            'Single-seed variants use seed 42, not the best validation seed.',
            'Official val was used for early stopping and historical selection, not an untouched test.',
            'Intervals are marginal, not adjusted for multiple comparisons.',
            'AUC uses logits. Logloss is uncalibrated to avoid fitting subset calibrators on val.',
            'Checkpoint bytes exclude shared feature caches and data; train minutes are summed run times, not wall time.',
        ],
    })


if __name__ == '__main__':
    main()
