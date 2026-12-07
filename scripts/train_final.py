"""Train the existing final ensemble and refit it, with per-run restart support.

Run from the repository root. CPU XGBoost and one neural device run concurrently.
Completed runs are reused only when their feature provenance and config match.
"""
import argparse
import concurrent.futures
import dataclasses
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from ctr.config import PathsConfig
from ctr.experiments import EXPERIMENTS, FINAL_BLOCKS
from ctr.features.assemble import feature_signature
from ctr.finalize import final_rounds
from ctr.provenance import read_json, write_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,required=True)
    p.add_argument('--work-dir',type=Path,default=Path('work'))
    p.add_argument('--neural-device',choices=['cpu','cuda','mps'],required=True)
    a=p.parse_args();paths=PathsConfig(a.data_dir.resolve(),a.work_dir.resolve())
    root=paths.work_dir/'final_training';logs=root/'logs';logs.mkdir(parents=True,exist_ok=True)
    env={**os.environ,'PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'4','OPENBLAS_NUM_THREADS':'4','VECLIB_MAXIMUM_THREADS':'4'}
    def command(label,arguments):
        started=time.time();status=root/(label+'.json')
        with (logs/(label+'.log')).open('a') as log:
            proc=subprocess.Popen([sys.executable,*arguments],stdout=log,stderr=subprocess.STDOUT,env=env)
            write_json(status,{'status':'running','pid':proc.pid,'started_unix':started,'argv':arguments})
            print('START',label,'pid',proc.pid,flush=True)
            rc=proc.wait()
        write_json(status,{'status':'complete' if rc==0 else 'failed','returncode':rc,
                           'seconds':time.time()-started,'argv':arguments})
        print('DONE',label,'exit',rc,'seconds',round(time.time()-started),flush=True)
        if rc:raise RuntimeError(f'{label} failed; see {logs/(label+".log")}')
    common=['--data-dir',str(paths.data_dir),'--work-dir',str(paths.work_dir)]
    def features(mode):
        command('features_'+mode,['-m','ctr.features.assemble',*common,'--mode',mode,'--blocks',*FINAL_BLOCKS])
    def completed(name,seed,mode,device):
        run=name+('' if seed is None else f'_seed{seed}')
        d=paths.run_dir/mode/run;r=read_json(d/'result.json')
        if not r:return False
        cfg=EXPERIMENTS[name]
        expected=dataclasses.asdict(cfg.model)
        expected['params']={**expected['params'],'device':device}
        if seed is not None:expected['seed']=seed
        if mode=='train_val':expected['num_rounds']=final_rounds(paths,run,1.15)
        # JSON normalizes tuples to lists.
        expected=json.loads(json.dumps(expected))
        files=['result.json','test_pred.npy','test_rows.parquet']
        files+=['model.pt'] if cfg.model.name=='neural' else ['model.xgb.json','categories.npz']
        if mode=='train':files+=['val_pred.npy','val_rows.parquet']
        return (all((d/f).is_file() for f in files) and r['model_config']==expected
                and r['feature_signature']==feature_signature(paths,mode,cfg.blocks,cfg.drop))
    def group(names,device,final_features):
        for mode in ['train','train_val']:
            if mode=='train_val':final_features.result()
            for name in names:
                for seed in [None,1,2]:
                    run=name+('' if seed is None else f'_seed{seed}')
                    if completed(name,seed,mode,device):
                        print('REUSE',mode,run,flush=True);continue
                    args=(['-m','ctr.train',*common,'--exp',name,'--device',device]
                          + ([] if seed is None else ['--seed',str(seed)])) if mode=='train' else [
                              '-m','ctr.finalize',*common,'--runs',run]
                    command(mode+'_'+run,args)
    features('train')
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        f=pool.submit(features,'train_val')
        cpu=pool.submit(group,['x_xgb'],'cpu',f)
        neural=pool.submit(group,['x_dcn','x_tabm'],a.neural_device,f)
        cpu.result();neural.result();f.result()
    write_json(root/'complete.json',{'status':'complete','finished_unix':time.time(),
                                    'members':9,'fitted_runs':18,'neural_device':a.neural_device})


if __name__=='__main__':main()
