"""Time-safe smoothed click rates (item, user, attribute hierarchy).

``labels`` sees labelled rows of earlier hours.  For val and test that is the
same as freezing at the split boundary (their own labels are never used), while
training rows get fresh statistics and full coverage.  ``labels_day`` only sees
completed periods (day0 -> day1 -> val -> test) and is kept for the ablation.
In both, labels of the current session are subtracted from item and user
statistics: val and test never have them.
"""

from typing import Dict, Sequence

import numpy as np
import polars as pl

from ctr.features.encodings import past_label_stats, smooth_rate
from ctr.features.registry import BuildContext, FeatureBlock, register_block

__all__ = ["label_block", "day_label_block"]

_GLOBAL_CTR = 0.095


def _prepared_frame(context: BuildContext) -> pl.DataFrame:
    return context.tables.impressions.with_columns(
        pl.lit("all").alias("everything"),
        pl.coalesce("condition", "condition_furniture").alias("any_condition"),
    )


def _label_columns(context: BuildContext, blocks: np.ndarray) -> FeatureBlock:
    frame = _prepared_frame(context)

    def stats(keys: Sequence[str]) -> np.ndarray:
        return past_label_stats(frame, keys, context.labelled, blocks)

    def without_session(keys: Sequence[str]) -> np.ndarray:
        """Statistics for ``keys`` minus what the row's own session contributed."""
        return stats(keys) - stats(("session_id", *[k for k in keys if k != "everything"]))

    total = without_session(("everything",))
    global_rate = smooth_rate(total, np.full(len(total), _GLOBAL_CTR), 200.0)
    category_rate = smooth_rate(without_session(("category",)), global_rate, 100.0)
    columns: Dict[str, np.ndarray] = {"cat_ctr": category_rate}

    def hierarchy(name: str, keys: Sequence[str], prior: np.ndarray, strength: float) -> np.ndarray:
        # Only the rate: group sizes of whole attribute levels just grow with time.
        columns[f"{name}_ctr"] = smooth_rate(without_session(keys), prior, strength)
        return columns[f"{name}_ctr"]

    condition = hierarchy("cond", ("category", "any_condition"), category_rate, 50.0)
    reviews = hierarchy("reviews", ("category", "seller_reviews"), category_rate, 50.0)
    subcategory = hierarchy("subcat", ("subcategory",), category_rate, 50.0)
    hierarchy("brand", ("subcategory", "brand"), subcategory, 50.0)
    hierarchy("seller", ("seller_reviews", "seller_rating", "seller_is_pro"), category_rate, 50.0)
    columns["item_prior_ctr"] = ((condition + reviews + subcategory) / 3.0).astype(np.float32)

    session_item = stats(("session_id", "item_id"))
    item = stats(("item_id",)) - session_item
    columns["item_ctr"] = smooth_rate(item, columns["item_prior_ctr"], 50.0)
    columns["item_n"] = np.log1p(item[:, 0])
    columns["item_clicks"] = np.log1p(item[:, 1])

    user = stats(("user_id",)) - stats(("session_id",))
    columns["user_ctr"] = smooth_rate(user, global_rate, 10.0)
    columns["user_n"] = user[:, 0]
    columns["user_clicks"] = user[:, 1]

    user_category = stats(("user_id", "category")) - stats(("session_id", "category"))
    columns["user_cat_ctr"] = smooth_rate(user_category, columns["user_ctr"], 5.0)
    columns["user_cat_n"] = user_category[:, 0]

    pair = stats(("user_id", "item_id")) - session_item
    columns["ui_labelled_shows"] = pair[:, 0]
    columns["ui_clicks"] = pair[:, 1]
    return FeatureBlock(columns=columns)


@register_block("labels")
def label_block(context: BuildContext) -> FeatureBlock:
    return _label_columns(context, context.tables.impressions["ts"].to_numpy() // 60)


@register_block("labels_day")
def day_label_block(context: BuildContext) -> FeatureBlock:
    return _label_columns(context, context.blocks)
