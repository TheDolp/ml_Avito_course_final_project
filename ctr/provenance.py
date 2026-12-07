"""Content fingerprints shared by prepared tables, feature caches and runs."""
import hashlib
import json
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path

PIPELINE_VERSION = 2  # purged tune sessions and own-session-free KNN prior


def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def feature_code_digest() -> str:
    root = Path(__file__).parent
    files = [root / 'config.py', root / 'provenance.py']
    files += sorted((root / 'data').glob('*.py'))
    files += sorted((root / 'features').glob('*.py'))
    return digest_json({str(p.relative_to(root)): digest_file(p) for p in files})


def raw_manifest(paths) -> dict:
    return {name: digest_file(paths.data_dir / name) for name in
            ('train.parquet', 'val.parquet', 'test.parquet', 'item_embeddings.parquet')}


def row_digest(ids) -> str:
    return digest_json(ids.to_list())


def read_json(path: Path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + '\n')
    temp.replace(path)


def runtime_versions() -> dict:
    versions = {}
    for name in ('numpy', 'pandas', 'polars', 'pyarrow', 'scikit-learn', 'xgboost', 'torch'):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions
