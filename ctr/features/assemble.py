"""Build feature blocks once, cache them, and assemble experiment matrices.

A mode fixes which labels statistics may use and which rows are fitted and
validated: ``train`` for model selection on val, ``tune`` for hyper-parameter
search on the last hours of train (so val is not tuned against), ``train_val``
for the final test predictions.

Run: ``python -m ctr.features.assemble --data-dir <raw> --blocks context labels``
"""

import argparse
import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import polars as pl

from ctr.config import PathsConfig
from ctr.data.tables import load_tables
from ctr.data.prepare import ensure_tables
from ctr.provenance import PIPELINE_VERSION, digest_file, digest_json, row_digest, read_json, write_json
from ctr.features import (context, exposure, history, labels, sequences,  # noqa: F401
                          similarity, simtier)
from ctr.features.registry import BLOCKS, BuildContext, time_blocks

__all__ = ["MODES", "Mode", "Matrix", "row_mask", "build_blocks", "load_matrix"]

logger = logging.getLogger(__name__)

_TUNE_CUT = 1440 + 16 * 60
_IS_TRAIN = pl.col("split") == "train"
_IS_TRAIN_VAL = pl.col("split").is_in(["train", "val"])


@dataclass(frozen=True)
class Mode:
    """Which rows give labels to statistics, which are fitted, which validate."""

    labelled: pl.Expr
    fit: pl.Expr
    valid: Optional[pl.Expr]


MODES: Dict[str, Mode] = {
    "train": Mode(_IS_TRAIN, _IS_TRAIN, pl.col("split") == "val"),
    "train_val": Mode(_IS_TRAIN_VAL, _IS_TRAIN_VAL, None),
    "day0": Mode(_IS_TRAIN & (pl.col("ts") < 1440), _IS_TRAIN & (pl.col("ts") < 1440),
                 pl.col("split") == "val"),
    "tune": Mode(_IS_TRAIN & (pl.col("ts") < _TUNE_CUT), _IS_TRAIN & (pl.col("ts") < _TUNE_CUT),
                 _IS_TRAIN & (pl.col("ts") >= _TUNE_CUT)),
}


def row_mask(frame: pl.DataFrame, expression: pl.Expr) -> np.ndarray:
    return frame.select(expression).to_series().to_numpy()


def purged_temporal_masks(frame: pl.DataFrame, cut: int, eligible=None):
    """Keep the right holdout intact; remove crossing sessions from left fit."""
    eligible = np.ones(frame.height, dtype=bool) if eligible is None else eligible
    left = eligible & (frame["ts"].to_numpy() < cut)
    right = eligible & (frame["ts"].to_numpy() >= cut)
    crossing = frame.filter(pl.Series(right))["session_id"].unique()
    left &= ~frame["session_id"].is_in(crossing.implode()).to_numpy()
    return left, right


def mode_masks(frame: pl.DataFrame, mode: str):
    cfg = MODES[mode]
    if mode == "tune":
        fit, valid = purged_temporal_masks(frame, _TUNE_CUT, row_mask(frame, _IS_TRAIN))
        return fit.copy(), fit, valid
    return (row_mask(frame, cfg.labelled), row_mask(frame, cfg.fit),
            None if cfg.valid is None else row_mask(frame, cfg.valid))


@dataclass(frozen=True)
class Matrix:
    X: pd.DataFrame
    categorical: List[str]
    meta: pl.DataFrame


def _block_path(paths: PathsConfig, mode: str, name: str) -> Path:
    return paths.feature_dir / mode / f"{name}.parquet"


def build_blocks(paths: PathsConfig, mode: str, names: Sequence[str],
                 overwrite: bool = False) -> None:
    prepared = ensure_tables(paths)
    rows = pl.read_parquet(paths.cache_dir / "impressions.parquet", columns=["row_id"])["row_id"]
    if rows.n_unique() != len(rows):
        raise ValueError("Prepared row_id values must be unique")
    signature = {"pipeline_version": PIPELINE_VERSION, "prepared": prepared,
                 "mode": mode, "tune_cut": _TUNE_CUT, "row_sha256": row_digest(rows)}
    missing = []
    for name in names:
        target = _block_path(paths, mode, name)
        manifest = read_json(target.with_suffix(".manifest.json"))
        cats = target.with_suffix(".json")
        if (overwrite or not target.exists() or not cats.exists() or not manifest
                or not target.with_suffix(".state.json").exists()
                or manifest.get("state_sha256") != digest_file(target.with_suffix(".state.json"))
                or manifest.get("input") != signature
                or manifest.get("data_sha256") != digest_file(target)
                or manifest.get("categorical_sha256") != digest_file(cats)):
            missing.append(name)
    if not missing:
        return
    tables = load_tables(paths)
    labelled, _, _ = mode_masks(tables.impressions, mode)
    build_context = BuildContext(tables=tables, labelled=labelled, blocks=time_blocks(tables))
    (paths.feature_dir / mode).mkdir(parents=True, exist_ok=True)
    for name in missing:
        started = time.time()
        block = BLOCKS[name](build_context)
        target = _block_path(paths, mode, name)
        frame = pl.DataFrame(block.columns)
        if frame.height != len(rows):
            raise ValueError(f"{name}: feature rows do not match prepared row_id")
        frame.write_parquet(target)
        target.with_suffix(".json").write_text(json.dumps(block.categorical))
        write_json(target.with_suffix(".state.json"), block.state)
        write_json(target.with_suffix(".manifest.json"), {
            "input": signature, "data_sha256": digest_file(target),
            "categorical_sha256": digest_file(target.with_suffix(".json")),
            "columns": frame.columns, "rows": frame.height,
            "state_sha256": digest_file(target.with_suffix(".state.json")),
        })
        logger.info("block %s/%s: %d columns in %.1fs", mode, name, len(block.columns),
                    time.time() - started)


def feature_signature(paths: PathsConfig, mode: str, names: Sequence[str], drop=()) -> str:
    return digest_json({"order": list(names), "blocks": {n: read_json(_block_path(paths, mode, n).with_suffix(".manifest.json"))
                                   for n in names}, "drop": list(drop)})


def load_matrix(paths: PathsConfig, mode: str, names: Sequence[str],
                drop: Tuple[str, ...] = ()) -> Matrix:
    """Concatenate cached blocks (rows follow ``impressions``)."""
    build_blocks(paths, mode, names)
    frames, categorical = [], []
    for name in names:
        source = _block_path(paths, mode, name)
        frames.append(pl.read_parquet(source))
        categorical += json.loads(source.with_suffix(".json").read_text())
    table = pl.concat(frames, how="horizontal")
    if drop:
        table = table.drop([c for c in table.columns if any(c.startswith(d) for d in drop)])
    categorical = [c for c in categorical if c in table.columns]
    meta = pl.read_parquet(paths.cache_dir / "impressions.parquet",
                           columns=["row_id", "split", "user_id", "item_id", "session_id",
                                    "category", "clicked", "ts", "history_count"])
    expected_rows = row_digest(meta["row_id"])
    for name in names:
        manifest = read_json(_block_path(paths, mode, name).with_suffix(".manifest.json"))
        if manifest["input"]["row_sha256"] != expected_rows or manifest["rows"] != meta.height:
            raise ValueError(f"{name}: row_id alignment mismatch")
    frame = pd.DataFrame({c: table[c].to_numpy() for c in table.columns})
    return Matrix(X=frame, categorical=categorical, meta=meta)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--mode", choices=sorted(MODES), default="train")
    parser.add_argument("--blocks", nargs="+", default=sorted(BLOCKS))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = PathsConfig(data_dir=args.data_dir, work_dir=args.work_dir)
    build_blocks(paths, args.mode, args.blocks, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
