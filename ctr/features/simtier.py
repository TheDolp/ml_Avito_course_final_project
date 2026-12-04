"""SimTier: how many viewed listings fall into each similarity tier of the candidate.

Tier edges are label-free quantiles of candidate-history cosines on train rows, so the block is
a compact histogram instead of the max/mean summaries of ``similarity``.
"""

from typing import Dict

import numpy as np
import torch

from ctr.features.context import encode_codes
from ctr.features.registry import BuildContext, FeatureBlock, register_block
from ctr.features.similarity import device

__all__ = ["simtier_block"]

_TIERS = 8
_BATCH = 4096


def _candidate_history_cosines(vectors: torch.Tensor, history: torch.Tensor,
                               candidate: torch.Tensor) -> torch.Tensor:
    out = torch.full(history.shape, float("nan"), device=vectors.device)
    for start in range(0, history.shape[0], _BATCH):
        index = history[start:start + _BATCH]
        mask = index >= 0
        cos = torch.einsum("bd,bkd->bk", vectors[candidate[start:start + _BATCH]],
                           vectors[index.clamp_min(0)])
        out[start:start + _BATCH] = torch.where(mask, cos, float("nan"))
    return out


@register_block("simtier")
def simtier_block(context: BuildContext) -> FeatureBlock:
    tables = context.tables
    rows = tables.row_history_index
    has = np.flatnonzero(rows >= 0)
    target = device()
    history = torch.from_numpy(tables.history_items[rows[has]]).to(target)
    candidate = torch.from_numpy(tables.row_item_index[has]).to(target)
    categories = torch.from_numpy(
        encode_codes(tables.items["category"]).astype(np.int64)).to(target)
    same = (history >= 0) & (categories[history.clamp_min(0)] == categories[candidate][:, None])
    columns: Dict[str, np.ndarray] = {}
    for prefix, matrix in (("text", tables.text), ("image", tables.image)):
        vectors = torch.from_numpy(matrix.copy()).to(target)
        vectors = vectors / vectors.norm(dim=1, keepdim=True).clamp_min(1e-8)
        cos = _candidate_history_cosines(vectors, history, candidate)
        valid = ~torch.isnan(cos)
        in_train = torch.from_numpy(
            (tables.impressions["split"].to_numpy() == "train")[has]).to(target)
        sample = cos[valid & in_train[:, None]]
        sample = sample[:: max(1, sample.numel() // 1_000_000)]
        edges = torch.quantile(sample, torch.linspace(0, 1, _TIERS + 1, device=target)[1:-1])
        tier = torch.bucketize(torch.nan_to_num(cos, nan=-2.0), edges)
        for name, mask in (("all", valid), ("cat", valid & same)):
            for t in range(_TIERS):
                values = np.zeros(rows.size, dtype=np.float32)
                values[has] = (((tier == t) & mask).sum(dim=1)).float().cpu().numpy()
                columns[f"tier_{prefix}_{name}{t}"] = values
    return FeatureBlock(columns=columns)
