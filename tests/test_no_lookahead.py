"""Look-ahead checks for every feature block that depends on other rows.

1. Delete every row at or after minute ``T`` except the rows of minute ``T``
   being scored: their features must not change.
2. Shuffle the labels of the current and all later time blocks: label features
   of the current block must not change.

Run on a machine with the prepared tables: ``python -m tests.test_no_lookahead
--data-dir data --work-dir work``
"""

import argparse
import dataclasses
import logging
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl

from ctr.config import TARGET, PathsConfig
from ctr.data.tables import Tables, load_tables
from ctr.features import exposure, history, labels, sequences, similarity  # noqa: F401
from ctr.features.registry import BLOCKS, BuildContext, time_blocks

logger = logging.getLogger(__name__)

_ROW_DEPENDENT = ("exposure", "history", "labels", "labels_day", "past_sim", "knn")


def _build(tables: Tables, name: str, labelled_splits: Sequence[str],
           focus: np.ndarray) -> dict:
    labelled = tables.impressions["split"].is_in(list(labelled_splits)).to_numpy()
    context = BuildContext(tables=tables, labelled=labelled, blocks=time_blocks(tables),
                           focus=focus)
    return BLOCKS[name](context).columns


def _assert_equal(full: dict, partial: dict, rows_full: np.ndarray, rows_part: np.ndarray,
                  name: str) -> None:
    for column, values in full.items():
        left = np.asarray(values)[rows_full].astype(np.float64)
        right = np.asarray(partial[column])[rows_part].astype(np.float64)
        same = np.isclose(left, right, equal_nan=True, rtol=1e-5, atol=1e-6)
        if not same.all():
            raise AssertionError(f"{name}.{column}: {(~same).sum()} of {same.size} rows differ")


def check_future_rows_are_invisible(tables: Tables, cut: int, mode: Sequence[str]) -> None:
    impressions = tables.impressions.with_row_index("__row")
    stamps = impressions["ts"].to_numpy()
    scored = np.flatnonzero(stamps == cut)
    keep = (stamps < cut) | (stamps == cut)
    # Keep only a handful of the same-minute rows, so same-minute twins disappear too.
    same_minute = scored[::3]
    keep[np.setdiff1d(scored, same_minute)] = False
    subset = dataclasses.replace(tables, impressions=tables.impressions.filter(pl.Series(keep)))
    positions = np.cumsum(keep) - 1
    for name in _ROW_DEPENDENT:
        _assert_equal(_build(tables, name, mode, same_minute),
                      _build(subset, name, mode, positions[same_minute]),
                      same_minute, positions[same_minute], name)
        logger.info("cut=%d: %s ok", cut, name)
    logger.info("cut=%d: %d rows unchanged without any later or same-minute row",
                cut, same_minute.size)


def check_later_labels_are_invisible(tables: Tables, cut_hour: int, mode: Sequence[str]) -> None:
    """Shuffle labels of the current and later hours: rows of that hour must not move."""
    hours = tables.impressions["ts"].to_numpy().astype(np.int64) // 60
    values = tables.impressions[TARGET].cast(pl.Float64).to_numpy().copy()
    later = np.flatnonzero((hours >= cut_hour) & ~np.isnan(values))
    shuffled = values.copy()
    shuffled[later] = np.random.default_rng(cut_hour).permutation(values[later])
    column = pl.Series(TARGET, shuffled).fill_nan(None).cast(pl.UInt8)
    changed = dataclasses.replace(tables, impressions=tables.impressions.with_columns(column))
    rows = np.flatnonzero(hours == cut_hour)
    names = ["labels", "past_sim", "knn"]
    if cut_hour % 24 == 0:
        names.append("labels_day")
    for name in names:
        _assert_equal(_build(tables, name, mode, rows), _build(changed, name, mode, rows),
                      rows, rows, name)
    logger.info("hour=%d: %s unchanged after shuffling current and later labels", cut_hour, names)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--cuts", type=int, nargs="*",
                        default=[1440 + 12 * 60, 2 * 1440 + 9 * 60 + 7, 2 * 1440 + 20 * 60 + 31],
                        help="minutes at which all later rows are removed")
    parser.add_argument("--hours", type=int, nargs="*", default=[24, 38, 48],
                        help="hours from which labels are shuffled")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    tables = load_tables(PathsConfig(data_dir=args.data_dir, work_dir=args.work_dir))
    mode = ("train", "val")
    for cut in args.cuts:
        check_future_rows_are_invisible(tables, cut, mode)
    for cut_hour in args.hours:
        check_later_labels_are_invisible(tables, cut_hour, mode)
    logger.info("no look-ahead detected")


if __name__ == "__main__":
    main()
