"""Package trained checkpoints and preprocessing state without dataset rows/vectors."""
import argparse
import shutil
import tempfile
from pathlib import Path

from ctr.bundle import MODEL_FILES
from ctr.config import PathsConfig
from ctr.features.assemble import feature_signature
from ctr.provenance import PIPELINE_VERSION, digest_file, feature_code_digest, read_json, write_json
from ctr.submit import prediction_manifest


def export_weights(paths, runs, mode, calibration, out):
    if mode not in ('train', 'train_val') or not runs or len(set(runs)) != len(runs):
        raise ValueError('Specify unique runs and mode train/train_val')
    if out.exists():
        raise FileExistsError(out)
    report=read_json(calibration)
    key='val_runs' if mode=='train' else 'test_runs'
    if not report or set(report.get(key,[]))!=set(runs):
        raise ValueError('Calibration must use the same ensemble')
    if report.get('prediction_manifests',{}).get(mode)!=prediction_manifest(paths,mode,runs):
        raise ValueError('Calibration provenance differs; rerun ctr.submit')
    prepared=read_json(paths.cache_dir/'manifest.json')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='weights-',dir=out.parent) as temp:
        dest=Path(temp)/'ready';dest.mkdir()
        for run in runs:
            if Path(run).name!=run or run in ('.','..'):raise ValueError('Invalid run name')
            source=paths.run_dir/mode/run;r=read_json(source/'result.json')
            if r['feature_signature']!=feature_signature(paths,mode,r['blocks'],r.get('drop',[])):
                raise ValueError(f'{run}: stale features')
            target=dest/'models'/run;target.mkdir(parents=True)
            for name in (*MODEL_FILES[r['model']],'result.json'):
                shutil.copy2(source/name,target/name)
            state=target/'feature_state';state.mkdir()
            for block in r['blocks']:
                shutil.copy2(paths.feature_dir/mode/(block+'.state.json'),state/(block+'.state.json'))
                manifest=read_json(paths.feature_dir/mode/(block+'.manifest.json'))
                write_json(state/(block+'.schema.json'),{'columns':manifest['columns']})
        manifest={'format_version':1,'kind':'official_snapshot_weights','pipeline_version':PIPELINE_VERSION,
                  'mode':mode,'split':'val' if mode=='train' else 'test','runs':runs,'platt':report['platt'],
                  'raw_sha256':prepared['raw'],'feature_code_sha256':feature_code_digest(),
                  'runtime':prepared['runtime'],
                  'files':{str(p.relative_to(dest)):digest_file(p) for p in dest.rglob('*') if p.is_file()}}
        write_json(dest/'manifest.json',manifest)
        shutil.move(str(dest),str(out))
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--work-dir',type=Path,default=Path('work'))
    p.add_argument('--runs',nargs='+',required=True)
    p.add_argument('--mode',choices=['train','train_val'],default='train_val')
    p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();export_weights(PathsConfig(a.data_dir,a.work_dir),a.runs,a.mode,a.calibration,a.out)


if __name__=='__main__':main()
