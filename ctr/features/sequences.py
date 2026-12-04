"""Similarity of the candidate to what the same device saw or clicked earlier.

``shown_*`` compares with listings shown at a strictly earlier minute (no labels,
the candidate itself excluded); ``clicked_*`` with listings clicked in earlier
hours of *other* sessions, using only rows whose labels are visible.
"""

from typing import Dict, Tuple

import numpy as np
import torch

from ctr.config import TARGET
from ctr.data.tables import Tables
from ctr.features.context import encode_codes
from ctr.features.registry import BuildContext, FeatureBlock, register_block
from ctr.features.similarity import device

__all__ = ["past_similarity_block", "earlier_pairs"]

_MAX_EARLIER = 50
_BATCH = 200_000


def earlier_pairs(users: np.ndarray, stamps: np.ndarray,
                  limit: int = _MAX_EARLIER) -> Tuple[np.ndarray, np.ndarray]:
    """Pairs ``(row, earlier row of the same device)`` with a strictly earlier minute.

    At most ``limit`` most recent earlier rows are kept per row.
    """
    _, codes = np.unique(users, return_inverse=True)
    order = np.lexsort((stamps, codes))
    sorted_codes, sorted_stamps = codes[order], stamps[order]
    position = np.arange(order.size)
    new_group = np.r_[True, sorted_codes[1:] != sorted_codes[:-1]]
    group_start = np.maximum.accumulate(np.where(new_group, position, 0))
    new_minute = new_group | np.r_[True, sorted_stamps[1:] != sorted_stamps[:-1]]
    minute_start = np.maximum.accumulate(np.where(new_minute, position, 0))
    first = np.maximum(group_start, minute_start - limit)
    counts = minute_start - first
    left = np.repeat(position, counts)
    offsets = np.arange(counts.sum()) - np.repeat(np.cumsum(counts) - counts, counts)
    right = np.repeat(first, counts) + offsets
    return order[left], order[right]


def _aggregate(row: torch.Tensor, values: torch.Tensor, size: int) -> Dict[str, torch.Tensor]:
    count = torch.zeros(size, device=values.device).index_add_(0, row, torch.ones_like(values))
    total = torch.zeros(size, device=values.device).index_add_(0, row, values)
    best = torch.full((size,), -2.0, device=values.device).scatter_reduce_(
        0, row, values, reduce="amax", include_self=True)
    empty = count == 0
    return {"count": count, "mean": torch.where(empty, float("nan"), total / count.clamp_min(1)),
            "max": torch.where(empty, float("nan"), best)}


def _pair_cosines(vectors: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    out = torch.empty(left.numel(), device=vectors.device)
    for start in range(0, left.numel(), _BATCH):
        a = vectors[left[start:start + _BATCH]]
        b = vectors[right[start:start + _BATCH]]
        out[start:start + _BATCH] = (a * b).sum(dim=1)
    return out


def _normalised(tables: Tables, matrix: np.ndarray, target: torch.device) -> torch.Tensor:
    categories = torch.from_numpy(
        encode_codes(tables.items["category"]).astype(np.int64)).to(target)
    values = torch.from_numpy(matrix.copy()).to(target)
    for code in torch.unique(categories):
        mask = categories == code
        values[mask] = values[mask] - values[mask].mean(dim=0)
    return values / values.norm(dim=1, keepdim=True).clamp_min(1e-8)


@register_block("past_sim")
def past_similarity_block(context: BuildContext) -> FeatureBlock:
    tables = context.tables
    frame = tables.impressions
    stamps = frame["ts"].to_numpy().astype(np.int64)
    row, earlier = earlier_pairs(frame["user_id"].to_numpy(), stamps)
    item = tables.row_item_index
    session = frame["session_id"].rank(method="dense").to_numpy()
    clicked = np.nan_to_num(frame[TARGET].cast(float).to_numpy()) > 0.5
    shown = item[row] != item[earlier]
    liked = (context.labelled[earlier] & clicked[earlier]
             & (stamps[earlier] // 60 < stamps[row] // 60)
             & (session[earlier] != session[row]))

    target = device()
    row_t = torch.from_numpy(row).to(target)
    left = torch.from_numpy(item[row]).to(target)
    right = torch.from_numpy(item[earlier]).to(target)
    columns: Dict[str, np.ndarray] = {}
    for prefix, matrix in (("text", tables.text), ("image", tables.image)):
        cos = _pair_cosines(_normalised(tables, matrix, target), left, right)
        for name, mask in (("shown", shown), ("clicked", liked)):
            keep = torch.from_numpy(mask).to(target)
            summary = _aggregate(row_t[keep], cos[keep], frame.height)
            columns[f"{name}_{prefix}_max"] = summary["max"].cpu().numpy()
            columns[f"{name}_{prefix}_mean"] = summary["mean"].cpu().numpy()
            if prefix == "text":
                columns[f"{name}_count"] = summary["count"].cpu().numpy()
    return FeatureBlock(columns=columns)
