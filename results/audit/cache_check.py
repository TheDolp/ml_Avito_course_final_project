from pathlib import Path
import sys,tempfile,json
import polars as pl
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'repository'))
from ctr.config import PathsConfig
import ctr.features.assemble as a
with tempfile.TemporaryDirectory() as tmp:
 p=PathsConfig(Path(tmp)/'nonexistent_raw',Path(tmp)/'work')
 d=p.feature_dir/'train';d.mkdir(parents=True)
 pl.DataFrame({'old_feature':[1.,2.]}).write_parquet(d/'context.parquet')
 def fail(*args,**kwargs): raise AssertionError('raw input was consulted')
 a.load_tables=fail
 a.build_blocks(p,'train',['context'])
 result={'existing_cache_reused_without_reading_inputs':True,'raw_directory_exists':p.data_dir.exists(),
 'explanation':'build_blocks returned because parquet exists, without validating raw data, feature config, or source-code version.'}
 (ROOT/'evidence/cache_check.json').write_text(json.dumps(result,indent=2)); print(result)
