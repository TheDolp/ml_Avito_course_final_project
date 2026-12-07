"""Checks and serialization for original-weight delivery; no training changes."""
import hashlib
import json
from pathlib import Path
from typing import Sequence
import numpy as np
import polars as pl

def digest_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def digest_json(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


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


def write_submission(template: Path, row_ids: Sequence[str], values: np.ndarray,
                     target: Path) -> None:
    """Fill ``click_probability`` for the template's rows, keeping its row order."""
    order = (pl.read_parquet(template, columns=["row_id"]) if template.suffix == ".parquet"
             else pl.read_csv(template).select("row_id")).with_row_index("__order")
    if order["row_id"].n_unique() != order.height or len(set(row_ids)) != len(row_ids):
        raise ValueError("Duplicate row_id in predictions or template")
    if len(values) != len(row_ids) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    table = pl.DataFrame({"row_id": row_ids, "click_probability": values})
    joined = order.join(table, on="row_id", how="left").sort("__order")
    if joined["click_probability"].null_count() or joined.height != len(row_ids):
        raise ValueError(f"{template.name}: rows do not match the predictions")
    joined.select("row_id", "click_probability").write_csv(target, float_precision=8)



def check_reference(ids, values, reference, tolerance=2e-6):
    frame = pl.read_csv(reference)
    if frame.columns != ['row_id', 'click_probability'] or frame['row_id'].n_unique() != frame.height:
        raise ValueError('Invalid reference CSV')
    expected = pl.DataFrame({'row_id': ids}).join(frame, on='row_id', how='left', maintain_order='left')
    if expected.height != frame.height or expected['click_probability'].null_count():
        raise ValueError('Reference row IDs differ')
    p = expected['click_probability'].to_numpy()
    error = float(np.max(np.abs(values - p)))
    if not np.isfinite(p).all() or not np.isfinite(error) or error > tolerance:
        raise ValueError(f'Restored ensemble differs from reference: {error}; do not publish this bundle')
    return {'max_abs_error': error, 'tolerance': tolerance, 'reference_sha256': digest_file(reference)}
