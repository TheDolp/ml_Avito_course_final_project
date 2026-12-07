"""Turn the raw parquet files into three compact tables.

History is identical for every row of a device (all views happened before the
train period), so it is stored once per ``user_id`` instead of once per row.

Run: ``python -m ctr.data.prepare --data-dir <raw> --work-dir work``
"""

import argparse
import logging
from pathlib import Path
from typing import List

import polars as pl

from ctr.config import ITEM_ATTRIBUTES, SPLITS, TARGET, PathsConfig
from ctr.provenance import digest_file, feature_code_digest, raw_manifest, read_json, write_json, runtime_versions

__all__ = ["build_tables"]

logger = logging.getLogger(__name__)

_KEY_COLUMNS = ["row_id", "user_id", "request_id", "session_id", "item_id",
                "day_index", "hour", "minute", "history_count"]


def _read_impressions(paths: PathsConfig) -> pl.DataFrame:
    frames: List[pl.DataFrame] = []
    for split in SPLITS:
        source = paths.data_dir / f"{split}.parquet"
        columns = _KEY_COLUMNS + list(ITEM_ATTRIBUTES)
        if split != "test":
            columns = columns + [TARGET]
        frame = pl.read_parquet(source, columns=columns)
        if split == "test":
            frame = frame.with_columns(pl.lit(None, dtype=pl.UInt8).alias(TARGET))
        frame = frame.with_columns(pl.lit(split).alias("split"))
        frames.append(frame.select(["split", *_KEY_COLUMNS, TARGET, *ITEM_ATTRIBUTES]))
    minutes = (pl.col("day_index").cast(pl.Int32) * 1440
               + pl.col("hour").cast(pl.Int32) * 60
               + pl.col("minute").cast(pl.Int32))
    return pl.concat(frames).with_columns(minutes.alias("ts"))


def _read_history(paths: PathsConfig) -> pl.DataFrame:
    """One row per history event, one history per device."""
    frames: List[pl.DataFrame] = []
    for split in SPLITS:
        frame = pl.read_parquet(paths.data_dir / f"{split}.parquet",
                                columns=["user_id", "history"])
        frames.append(frame.unique(subset="user_id", keep="first", maintain_order=True))
    users = pl.concat(frames).unique(subset="user_id", keep="first", maintain_order=True)
    events = users.filter(pl.col("history").list.len() > 0).explode("history")
    return events.unnest("history").select(
        ["user_id", "recency_rank", "hours_before_training", "item_id", *ITEM_ATTRIBUTES]
    )


def _build_items(impressions: pl.DataFrame, history: pl.DataFrame) -> pl.DataFrame:
    columns = ["item_id", *ITEM_ATTRIBUTES]
    stacked = pl.concat([impressions.select(columns), history.select(columns)])
    distinct = stacked.unique()
    conflicts = distinct.height - distinct["item_id"].n_unique()
    logger.info("item_id values with more than one attribute snapshot: %d extra rows",
                conflicts)
    return stacked.unique(subset="item_id", keep="first", maintain_order=True)


def build_tables(paths: PathsConfig) -> None:
    """Write ``impressions``, ``history`` and ``items`` parquet files."""
    paths.cache_dir.mkdir(parents=True, exist_ok=True)
    raw = raw_manifest(paths)
    impressions = _read_impressions(paths)
    history = _read_history(paths)
    items = _build_items(impressions, history)
    impressions.write_parquet(paths.cache_dir / "impressions.parquet")
    history.write_parquet(paths.cache_dir / "history.parquet")
    items.write_parquet(paths.cache_dir / "items.parquet")
    write_json(paths.cache_dir / "manifest.json", {
        "raw": raw, "code": feature_code_digest(), "runtime": runtime_versions(),
        "tables": {name: digest_file(paths.cache_dir / f"{name}.parquet")
                   for name in ("impressions", "items", "history")},
    })
    logger.info("impressions=%d history_events=%d users_with_history=%d items=%d",
                impressions.height, history.height,
                history["user_id"].n_unique(), items.height)


def ensure_tables(paths: PathsConfig) -> dict:
    manifest = read_json(paths.cache_dir / "manifest.json")
    expected = raw_manifest(paths)
    valid = (manifest and manifest.get("raw") == expected
             and manifest.get("code") == feature_code_digest()
             and manifest.get("runtime") == runtime_versions())
    if valid:
        valid = all((paths.cache_dir / f"{n}.parquet").exists()
                    and digest_file(paths.cache_dir / f"{n}.parquet") == manifest.get("tables", {}).get(n)
                    for n in ("impressions", "items", "history"))
    if not valid:
        logger.info("Prepared input fingerprint changed or is absent; rebuilding tables")
        build_tables(paths)
    return read_json(paths.cache_dir / "manifest.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_tables(PathsConfig(data_dir=args.data_dir, work_dir=args.work_dir))


if __name__ == "__main__":
    main()
