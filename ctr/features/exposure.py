"""Label-free exposure history: what was already shown, and how long ago.

Only rows with a strictly earlier timestamp are counted, over all splits, which
is what a serving system knows at request time.  Counts use fixed windows (not
cumulative totals) because the available look-back differs between splits.
"""

from typing import Dict

import numpy as np

from ctr.features.encodings import minutes_since_previous, past_counts, window_counts
from ctr.features.registry import BuildContext, FeatureBlock, register_block

__all__ = ["exposure_block"]

_KEYS = {
    "ui": ("user_id", "item_id"),
    "u": ("user_id",),
    "uc": ("user_id", "category"),
    "us": ("user_id", "subcategory"),
}
_DAY = 24 * 60


def _capped(gap: np.ndarray) -> np.ndarray:
    """Gaps longer than a day are indistinguishable from 'never' across splits."""
    return np.where(gap <= _DAY, gap, np.nan).astype(np.float32)


@register_block("exposure")
def exposure_block(context: BuildContext) -> FeatureBlock:
    frame = context.tables.impressions
    columns: Dict[str, np.ndarray] = {}
    for prefix, keys in _KEYS.items():
        columns[f"{prefix}_shows_24h"] = window_counts(frame, keys, _DAY)
        columns[f"{prefix}_minutes_since"] = _capped(minutes_since_previous(frame, keys))
    for prefix in ("ui", "u"):
        columns[f"{prefix}_shows_30m"] = window_counts(frame, _KEYS[prefix], 30)
    columns["s_prior_shows"] = past_counts(frame, ("session_id",))
    columns["s_minutes_since"] = minutes_since_previous(frame, ("session_id",))
    columns["si_prior_shows"] = past_counts(frame, ("session_id", "item_id"))

    stamps = frame["ts"].to_numpy()
    ordered = np.sort(stamps)
    total_day = (np.searchsorted(ordered, stamps, side="left")
                 - np.searchsorted(ordered, stamps - _DAY, side="left")).astype(np.float32)
    item_day = window_counts(frame, ("item_id",), _DAY)
    columns["item_shows_1h"] = np.log1p(window_counts(frame, ("item_id",), 60))
    columns["item_shows_24h"] = np.log1p(item_day)
    columns["item_share_24h"] = item_day / (total_day + 1000.0)
    return FeatureBlock(columns=columns)
