"""Match between the candidate listing and the device's pre-train view history.

History is static per device, so everything here is known before the train
period.  Recency is measured relative to the train start, not to the impression,
so that it means the same thing in every split.
"""

from typing import Dict

import numpy as np
import polars as pl

from ctr.data.tables import MAX_HISTORY, Tables
from ctr.features.context import encode_codes
from ctr.features.registry import BuildContext, FeatureBlock, register_block

__all__ = ["history_block"]

_SPAN = 10**6
_NEVER = _SPAN - 1
_MATCH_COLUMNS = ("category", "subcategory", "brand", "color", "size", "shoe_size",
                  "material", "product_type", "audience", "condition", "bag_kind",
                  "listing_kind")


def _item_codes(tables: Tables, name: str) -> np.ndarray:
    return encode_codes(tables.items[name])


def _masked_mean(values: np.ndarray, mask: np.ndarray) -> np.ndarray:
    count = mask.sum(axis=1)
    total = np.where(mask, np.nan_to_num(values), 0.0).sum(axis=1)
    return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)


def _first_match(mask: np.ndarray) -> np.ndarray:
    """Recency rank (1 = latest) of the first True per row, 0 when there is none."""
    found = mask.any(axis=1)
    return np.where(found, mask.argmax(axis=1) + 1, 0).astype(np.float32)


@register_block("history")
def history_block(context: BuildContext) -> FeatureBlock:
    tables = context.tables
    rows = tables.row_history_index
    has = rows >= 0
    n_rows = rows.size
    items = tables.history_items[rows[has]]
    hours = tables.history_hours[rows[has]]
    valid = items >= 0
    safe_items = np.where(valid, items, 0)
    candidate = tables.row_item_index[has]
    columns: Dict[str, np.ndarray] = {}

    def put(name: str, values: np.ndarray, empty: float = np.nan) -> None:
        full = np.full(n_rows, empty, dtype=np.float32)
        full[has] = values
        columns[name] = full

    def match_mask(codes: np.ndarray) -> np.ndarray:
        target = codes[candidate][:, None]
        return valid & (codes[safe_items] == target) & (target >= 0)

    length = valid.sum(axis=1)
    same_item = valid & (items == candidate[:, None])
    put("hist_len", length, 0.0)
    put("hist_item_views", same_item.sum(axis=1), 0.0)
    put("hist_item_rank", _first_match(same_item), 0.0)
    put("hist_item_hours", np.where(same_item.any(axis=1),
                                    hours[np.arange(len(hours)), same_item.argmax(axis=1)],
                                    np.nan))
    for name in _MATCH_COLUMNS:
        mask = match_mask(_item_codes(tables, name))
        put(f"hist_{name}_count", mask.sum(axis=1), 0.0)
        put(f"hist_{name}_share", mask.sum(axis=1) / length)
        put(f"hist_{name}_rank", _first_match(mask), 0.0)

    category = match_mask(_item_codes(tables, "category"))
    price = np.log1p(np.maximum(tables.items["price"].to_numpy().astype(np.float32), 0.0))
    history_price = price[safe_items]
    gap = price[candidate][:, None] - history_price
    put("hist_price_gap_cat", _masked_mean(gap, category))
    put("hist_price_gap_all", _masked_mean(gap, valid))
    nearest = np.where(category, np.abs(gap), np.inf).min(axis=1)
    put("hist_price_nearest_cat", np.where(np.isfinite(nearest), nearest, np.nan))
    last_cat = np.where(category.any(axis=1),
                        gap[np.arange(len(gap)), category.argmax(axis=1)], np.nan)
    put("hist_price_gap_last_cat", last_cat)

    reviews = tables.items["seller_reviews"].to_numpy()
    seller_match = valid & (reviews[safe_items] == reviews[candidate][:, None])
    put("hist_seller_reviews_share", seller_match.sum(axis=1) / length)
    pro = tables.items["seller_is_pro"].cast(pl.Float32).to_numpy()
    put("hist_pro_share", _masked_mean(pro[safe_items], valid))

    put("hist_hours_last", np.where(valid, hours, np.inf).min(axis=1))
    put("hist_views_24h", (valid & (hours <= 24)).sum(axis=1), 0.0)
    category_hours = np.where(category, hours, np.inf).min(axis=1)
    put("hist_hours_cat", np.where(np.isfinite(category_hours), category_hours, np.nan))
    put("hist_unique_share", _unique_counts(items, valid) / length)
    _add_popularity(tables, columns)
    return FeatureBlock(columns=columns)


def _unique_counts(items: np.ndarray, valid: np.ndarray) -> np.ndarray:
    ordered = np.sort(np.where(valid, items, -1), axis=1)
    first = np.ones_like(ordered, dtype=bool)
    first[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    return (first & (ordered >= 0)).sum(axis=1).astype(np.float32)


def _add_popularity(tables: Tables, columns: Dict[str, np.ndarray]) -> None:
    """Share of devices (with history, active before this moment) that viewed the candidate."""
    items = tables.history_items
    first = tables.impressions.group_by("user_id").agg(pl.col("ts").min().alias("first"))
    joined = tables.history_users.join(first, on="user_id", how="left", maintain_order="left")
    first_ts = joined["first"].cast(pl.Int64).fill_null(_NEVER).to_numpy()
    owners = np.repeat(np.arange(items.shape[0]), MAX_HISTORY)
    flat = items.ravel()
    pairs = np.unique(np.stack([owners[flat >= 0], flat[flat >= 0]], axis=1), axis=0)
    keys = np.sort(pairs[:, 1] * _SPAN + first_ts[pairs[:, 0]])
    candidate = tables.row_item_index.astype(np.int64)
    stamps = tables.impressions["ts"].to_numpy().astype(np.int64)
    viewers = (np.searchsorted(keys, candidate * _SPAN + stamps, side="left")
               - np.searchsorted(keys, candidate * _SPAN, side="left")).astype(np.float32)
    rows = tables.row_history_index
    has = np.flatnonzero(rows >= 0)
    own = ((items[rows[has]] == candidate[has][:, None]).any(axis=1)
           & (first_ts[rows[has]] < stamps[has]))
    viewers[has] -= own
    # A share, not a count: the number of devices seen so far grows with time, so a
    # raw count would mostly tell the model which day it is.
    active = np.searchsorted(np.sort(first_ts), stamps, side="left")
    columns["item_history_share"] = (viewers / (active + 100.0)).astype(np.float32)
