"""Serving-safe counters and label statistics.

Two rules keep every column computable at the moment the impression is shown:

* impression counters only look at rows with a strictly earlier timestamp
  (rows of the same minute are unordered and therefore invisible);
* label statistics only use labelled rows from strictly earlier blocks, so a
  row never sees its own label, its request, or anything later.
"""

from typing import Sequence

import numpy as np
import polars as pl

from ctr.config import TARGET

__all__ = ["past_counts", "window_counts", "minutes_since_previous", "past_label_stats",
           "smooth_rate"]

_ROW = "__row"
_NULL_KEY = "__none__"


def _clean_keys(frame: pl.DataFrame, keys: Sequence[str]) -> pl.DataFrame:
    return frame.with_columns([pl.col(k).cast(pl.String).fill_null(_NULL_KEY) for k in keys])


def past_counts(frame: pl.DataFrame, keys: Sequence[str]) -> np.ndarray:
    """Rows with the same ``keys`` and a strictly earlier ``ts``."""
    data = _clean_keys(frame.select([*keys, "ts"]), keys)
    rank = data.select(pl.col("ts").rank(method="min").over(list(keys)))
    return (rank.to_series().to_numpy() - 1).astype(np.float32)


def window_counts(frame: pl.DataFrame, keys: Sequence[str], minutes: int) -> np.ndarray:
    """Rows with the same ``keys`` in the window ``[ts - minutes, ts)``."""
    data = _clean_keys(frame.select([*keys, "ts"]), keys)
    codes = data.select(pl.struct(list(keys)).rank(method="dense")).to_series().to_numpy()
    stamps = data["ts"].to_numpy().astype(np.int64)
    span = int(stamps.max()) + minutes + 1
    composite = codes.astype(np.int64) * span + stamps
    ordered = np.sort(composite)
    counts = (np.searchsorted(ordered, composite, side="left")
              - np.searchsorted(ordered, composite - minutes, side="left"))
    return counts.astype(np.float32)


def minutes_since_previous(frame: pl.DataFrame, keys: Sequence[str]) -> np.ndarray:
    """Minutes since the previous strictly earlier row with the same ``keys``; NaN if none."""
    data = _clean_keys(frame.select([*keys, "ts"]), keys).with_row_index(_ROW)
    stamps = (data.select([*keys, "ts"]).unique().sort([*keys, "ts"])
              .with_columns(pl.col("ts").shift(1).over(list(keys)).alias("previous")))
    joined = data.join(stamps, on=[*keys, "ts"], how="left").sort(_ROW)
    gap = joined.select((pl.col("ts") - pl.col("previous")).cast(pl.Float32))
    return gap.to_series().fill_null(float("nan")).to_numpy()


def past_label_stats(frame: pl.DataFrame, keys: Sequence[str], labelled: np.ndarray,
                     blocks: np.ndarray) -> np.ndarray:
    """``[n, clicks]`` per row over labelled rows with equal keys in earlier blocks."""
    data = _clean_keys(frame.select([*keys, TARGET]), keys).with_columns(
        pl.Series("__labelled", labelled),
        pl.Series("__bucket", blocks, dtype=pl.Int64),
    ).with_row_index(_ROW)
    history = (data.filter(pl.col("__labelled"))
               .group_by([*keys, "__bucket"])
               .agg(pl.len().alias("__n"), pl.col(TARGET).cast(pl.Int64).sum().alias("__k"))
               .sort([*keys, "__bucket"])
               .with_columns(pl.col("__n").cum_sum().over(list(keys)),
                             pl.col("__k").cum_sum().over(list(keys)))
               .sort("__bucket"))
    probe = (data.select([_ROW, *keys, (pl.col("__bucket") - 1).alias("__visible")])
             .sort("__visible"))
    joined = probe.join_asof(history, left_on="__visible", right_on="__bucket",
                             by=list(keys), strategy="backward",
                             check_sortedness=False).sort(_ROW)
    return joined.select(pl.col("__n").fill_null(0), pl.col("__k").fill_null(0)).to_numpy().astype(
        np.float32)


def smooth_rate(stats: np.ndarray, prior: np.ndarray, strength: float) -> np.ndarray:
    """Beta-binomial style shrinkage of ``clicks / n`` towards ``prior``."""
    return ((stats[:, 1] + strength * prior) / (stats[:, 0] + strength)).astype(np.float32)
