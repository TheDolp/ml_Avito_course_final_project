import json
import subprocess
import sys
import dataclasses
from pathlib import Path
import numpy as np
import polars as pl
import pytest
from ctr.config import CATEGORICAL_ATTRIBUTES, ExperimentConfig, ModelConfig, PathsConfig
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
    paths = PathsConfig(root, tmp_path / 'work')
    from ctr.data.prepare import build_tables
    build_tables(paths)
    for split,name in [('val','val_predictions.csv'),('test','sample_submission.csv')]:
        pl.read_parquet(root/(split+'.parquet')).select('row_id').with_columns(pl.lit(0.).alias('click_probability')).write_csv(root/name)
    return paths


def test_original_three_architectures_roundtrip(dataset, tmp_path):
    from ctr.train import run_experiment
    from ctr.package_original import export_bundle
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
    for mode, split, filename in [('train','val','val_predictions.csv'),('train_val','test','sample_submission.csv')]:
        bundle=tmp_path/('bundle-'+split)
        export_bundle(dataset, names, mode, submission/'submission.json', bundle)
        output=tmp_path/(split+'.csv')
        subprocess.run([sys.executable,'-m','ctr.predict','--bundle',str(bundle),'--out',str(output),
                        '--reference',str(submission/filename)],check=True)
        np.testing.assert_allclose(pl.read_csv(output)['click_probability'],pl.read_csv(submission/filename)['click_probability'],atol=2e-6,rtol=0)
        assert not list(bundle.rglob('*pred.npy'))
        checkpoint=bundle/'models'/names[0]/'model.xgb.json'
        checkpoint.write_text(checkpoint.read_text()+' ')
        with pytest.raises(ValueError,match='checksum'):
            predict_bundle(bundle,tmp_path/'broken.csv')
    # Repeat the ablation CLI with nine original-format prediction folders.
    import shutil
    families=['x_xgb','x_tabm','x_dcn']
    all_names=[]
    for source,family in zip(names,families):
        for suffix in ['', '_seed1', '_seed2']:
            name=family+suffix;all_names.append(name)
            shutil.copytree(dataset.run_dir/'train'/source,dataset.run_dir/'train'/name)
    report=json.loads((submission/'submission.json').read_text())
    report['val_runs']=report['test_runs']=all_names
    (submission/'submission.json').write_text(json.dumps(report))
    result=tmp_path/'ablations.json'
    subprocess.run([sys.executable,'-m','scripts.ensemble_ablation','--data-dir',str(dataset.data_dir),
                    '--work-dir',str(dataset.work_dir),'--calibration',str(submission/'submission.json'),
                    '--out',str(result),'--bootstrap','5'],check=True,capture_output=True,text=True)
    measured=json.loads(result.read_text())
    assert measured['variants']['full_9']['n_models']==9
    assert set(measured['seed_summary'])==set(families)
    # Restore the original member list for the rejection check below.
    report['val_runs']=report['test_runs']=names
    (submission/'submission.json').write_text(json.dumps(report))
    # Reject caches whose row order no longer matches the raw dataset.
    cache=dataset.cache_dir/'impressions.parquet'
    pl.read_parquet(cache).reverse().write_parquet(cache)
    with pytest.raises(ValueError,match='row IDs/order'):
        export_bundle(dataset,names,'train',submission/'submission.json',tmp_path/'wrong-order')
