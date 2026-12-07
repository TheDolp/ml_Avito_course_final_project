"""Attributes of the shown listing itself (available without any history)."""

from typing import Dict, List

import numpy as np
import polars as pl

from ctr.config import CATEGORICAL_ATTRIBUTES
from ctr.features.registry import BuildContext, FeatureBlock, register_block

__all__ = ["encode_codes", "context_block"]

_LIST_COLUMNS = ("materials", "season")
_MAX_ELEMENTS = 20


def encode_codes(values: pl.Series, vocabulary=None) -> np.ndarray:
    """Use a persisted raw-value vocabulary; missing/unseen values map to -1."""
    text = values.cast(pl.String)
    if vocabulary is None:
        vocabulary = sorted(text.drop_nulls().unique().to_list())
    return text.replace_strict(dict(zip(vocabulary, range(len(vocabulary)))),
                               default=-1, return_dtype=pl.Int32).to_numpy()


def _multi_hot(values: pl.Series, prefix: str) -> Dict[str, np.ndarray]:
    """Indicator columns for the most frequent elements of a ``[a,b]`` string."""
    parts = (values.fill_null("").str.strip_chars("[]").str.split(",")
             .list.eval(pl.element().filter(pl.element() != "")))
    top = (parts.explode().drop_nulls().value_counts().sort(["count", values.name], descending=[True, False])
           .head(_MAX_ELEMENTS).to_series(0).to_list())
    return {f"{prefix}_has_{element}": parts.list.contains(element).to_numpy().astype(np.int8)
            for element in top}


def _relative_price(context: BuildContext) -> Dict[str, np.ndarray]:
    """Price position inside the catalogue (one vote per listing, label-free)."""
    items = context.tables.items.with_columns(
        pl.col("price").clip(lower_bound=0).log1p().alias("__log"),
        pl.coalesce("condition", "condition_furniture").alias("__condition"))
    groups = {"subcat": ["subcategory"], "brand": ["subcategory", "brand"],
              "condition": ["subcategory", "__condition"]}
    columns: Dict[str, np.ndarray] = {}
    candidate = context.tables.row_item_index
    for name, keys in groups.items():
        values = items.select(
            (pl.col("__log") - pl.col("__log").median().over(keys)).alias("gap"),
            (pl.col("__log").rank().over(keys) / pl.len().over(keys)).alias("rank"))
        columns[f"price_gap_{name}"] = values["gap"].to_numpy().astype(np.float32)[candidate]
        if name == "subcat":
            columns["price_rank_subcat"] = values["rank"].to_numpy().astype(np.float32)[candidate]
    return columns


@register_block("context")
def context_block(context: BuildContext) -> FeatureBlock:
    frame = context.tables.impressions
    columns: Dict[str, np.ndarray] = {}
    categorical: List[str] = []
    state = {"vocabularies": {}, "multi_hot_columns": {}}

    clothing = frame["condition_clothing"]
    columns["condition_quoted"] = clothing.fill_null("").str.starts_with('"').to_numpy().astype(
        np.int8)
    for name in CATEGORICAL_ATTRIBUTES:
        values = frame[name]
        if name == "condition_clothing":
            values = values.str.strip_chars('"')
        vocabulary = sorted(values.cast(pl.String).drop_nulls().unique().to_list())
        state["vocabularies"][name] = vocabulary
        columns[name] = encode_codes(values, vocabulary)
        categorical.append(name)
    for name in _LIST_COLUMNS:
        encoded = _multi_hot(frame[name], name)
        state["multi_hot_columns"][name] = list(encoded)
        columns.update(encoded)

    columns["price"] = frame["price"].to_numpy().astype(np.float32)
    columns["log_price"] = np.log1p(np.maximum(columns["price"], 0.0))
    columns.update(_relative_price(context))
    for name in ("image_count", "seller_rating", "seller_reviews", "history_count"):
        columns[name] = frame[name].cast(pl.Float32).fill_null(float("nan")).to_numpy()
    for name in ("delivery_available", "seller_is_pro", "has_image"):
        columns[name] = frame[name].cast(pl.Int8).fill_null(-1).to_numpy()
    return FeatureBlock(columns=columns, categorical=categorical, state=state)
