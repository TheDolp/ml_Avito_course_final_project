"""Export completed final runs, verify CPU inference, and measure final quality.

Writes a separate submission directory; never replaces historical submissions.
Run only after scripts.train_final has completed all train and train_val runs.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from ctr.provenance import digest_file, read_json, write_json
from scripts.compare_final import align
from scripts.ensemble_ablation import VARIANTS


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, required=True)
    p.add_argument('--work-dir', type=Path, default=Path('work'))
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--out', type=Path, default=Path('submission_corrected'))
    p.add_argument('--results', type=Path, default=Path('results/final_retrain'))
    a = p.parse_args()
    if read_json(a.work_dir / 'final_training/complete.json') is None:
        raise ValueError('Complete all 18 final runs first')
    a.results.mkdir(parents=True, exist_ok=True)
    private = a.work_dir / 'final_training'
    packages = private / 'packages'
    members = VARIANTS['full_9']
    env = {**os.environ, 'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
           'VECLIB_MAXIMUM_THREADS': '4', 'CUDA_VISIBLE_DEVICES': ''}
    steps = []

    def run(label, *args):
        started = time.time()
        with (private / 'logs' / (label + '.log')).open('w') as stream:
            subprocess.run([sys.executable, '-u', '-m', *map(str, args)],
                           stdout=stream, stderr=subprocess.STDOUT, env=env, check=True)
        steps.append({'label': label, 'seconds': time.time() - started,
                      'argv': list(map(str, args))})
        print(label, round(steps[-1]['seconds']), 'seconds', flush=True)
        write_json(a.results / 'packaging_steps.json', steps)

    common = ['--data-dir', a.data_dir, '--work-dir', a.work_dir]
    run('submit', 'ctr.submit', *common, '--val-runs', *members,
        '--test-runs', *members, '--out', a.out)
    checks = {}
    for mode, split, filename in [('train', 'val', 'val_predictions.csv'),
                                  ('train_val', 'test', 'sample_submission.csv')]:
        package = packages / ('final-' + split)
        if package.exists():
            raise FileExistsError(f'{package}: move the previous package before rerunning')
        run('weights_' + split, 'ctr.weights', *common, '--mode', mode,
            '--runs', *members, '--calibration', a.out / 'submission.json', '--out', package)
        restored = private / ('cpu_' + filename)
        run('score_' + split, 'ctr.score', *common, '--weights', package, '--out', restored)
        meta = pl.read_parquet(a.data_dir / (split + '.parquet'),
                               columns=['row_id', 'clicked'] if split == 'val' else ['row_id'])
        before, after = align(a.out / filename, meta['row_id']), align(restored, meta['row_id'])
        diff = np.abs(before - after)
        if diff.max() > 2e-6:
            raise ValueError(f'{split}: saved-weight inference differs by {diff.max()}')
        checks[split] = {'rows': len(after), 'max_abs_difference': float(diff.max()),
                         'mean_abs_difference': float(diff.mean()), 'tolerance': 2e-6,
                         'training_device_csv_sha256': digest_file(a.out / filename),
                         'cpu_csv_sha256': digest_file(restored)}
        if split == 'val':
            checks[split].update(training_device_auc=float(roc_auc_score(meta['clicked'], before)),
                                 cpu_auc=float(roc_auc_score(meta['clicked'], after)))
        shutil.copy2(a.out / filename, private / ('training_device_' + filename))
        shutil.copy2(restored, a.out / filename)
    report = read_json(a.out / 'submission.json')
    report['training_device_val_auc'] = report['val_auc']
    report['val_auc'] = checks['val']['cpu_auc']
    report['submission_scoring_backend'] = 'CPU restored checkpoints; original Platt coefficients'
    report['inference_verification'] = checks
    write_json(a.out / 'submission.json', report)
    write_json(a.results / 'inference_verification.json', checks)
    run('compare_original', 'scripts.compare_final', *common, '--baseline', a.baseline,
        '--candidate', a.out / 'val_predictions.csv', '--out', a.results / 'comparison.json')
    run('ensemble_ablation', 'scripts.ensemble_ablation', *common,
        '--out', a.results / 'ensemble_ablation.json')
    for mode in ['train', 'train_val']:
        for member in members:
            source = a.work_dir / 'runs' / mode / member / 'result.json'
            target = a.results / 'runs' / mode / (member + '.json')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    shutil.copy2(a.out / 'submission.json', a.results / 'submission.json')
    write_json(private / 'packaged.json', {'status': 'complete', 'finished_unix': time.time(),
               'submission': str(a.out), 'packages': str(packages), 'results': str(a.results)})


if __name__ == '__main__':
    main()
