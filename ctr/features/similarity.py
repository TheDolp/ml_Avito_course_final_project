"""Embedding features: similarity to history, content PCA and neighbour click rates."""

import logging
from typing import Dict, Tuple

import numpy as np
import polars as pl
import torch

from ctr.config import TARGET
from ctr.data.tables import Tables
from ctr.features.context import encode_codes
from ctr.features.registry import BuildContext, FeatureBlock, register_block

__all__ = ["similarity_block", "content_block", "knn_block", "device"]

logger = logging.getLogger(__name__)

_BATCH = 4096


def device(min_free_gb: float = 4.0) -> torch.device:
    """CUDA when the card has room (the server is shared), otherwise CPU."""
    if torch.cuda.is_available():
        free, _ = torch.cuda.mem_get_info()
        if free >= min_free_gb * 2**30:
            return torch.device("cuda")
        logger.warning("only %.1f GiB free on GPU, building features on CPU", free / 2**30)
    return torch.device("cpu")


def _normalise(matrix: torch.Tensor) -> torch.Tensor:
    return matrix / matrix.norm(dim=-1, keepdim=True).clamp_min(1e-8)


def _category_centred(matrix: np.ndarray, categories: np.ndarray,
                      target: torch.device) -> torch.Tensor:
    values = torch.from_numpy(matrix).to(target)
    codes = torch.from_numpy(categories.astype(np.int64)).to(target)
    for code in torch.unique(codes):
        mask = codes == code
        values[mask] = values[mask] - values[mask].mean(dim=0)
    return _normalise(values)


def _history_similarity(tables: Tables, vectors: torch.Tensor, prefix: str) -> Dict[str, np.ndarray]:
    rows = tables.row_history_index
    has = np.flatnonzero(rows >= 0)
    where = vectors.device
    history = torch.from_numpy(tables.history_items[rows[has]]).to(where)
    candidate = torch.from_numpy(tables.row_item_index[has]).to(where)
    category = torch.from_numpy(
        encode_codes(tables.items["category"]).astype(np.int64)).to(where)
    usable = vectors.abs().sum(dim=1) > 0
    names = ("max", "mean", "last", "top3", "centroid", "cat_max", "cat_mean")
    output = {name: np.full(rows.size, np.nan, dtype=np.float32) for name in names}
    for start in range(0, has.size, _BATCH):
        index = history[start:start + _BATCH]
        target = candidate[start:start + _BATCH]
        safe = index.clamp_min(0)
        mask = (index >= 0) & usable[safe] & usable[target][:, None]
        query = vectors[target]
        keys = vectors[safe]
        cos = torch.einsum("bd,bkd->bk", query, keys)
        count = mask.sum(dim=1)
        filled = cos.masked_fill(~mask, -2.0)
        top = filled.topk(3, dim=1).values
        top_mask = top > -1.5
        centroid = _normalise((keys * mask[:, :, None]).sum(dim=1))
        same = mask & (category[safe] == category[target][:, None])
        same_count = same.sum(dim=1)
        batch = {
            "max": filled.max(dim=1).values,
            "mean": (cos * mask).sum(dim=1) / count.clamp_min(1),
            "last": filled[:, 0],
            "top3": (top * top_mask).sum(dim=1) / top_mask.sum(dim=1).clamp_min(1),
            "centroid": (centroid * query).sum(dim=1),
            "cat_max": cos.masked_fill(~same, -2.0).max(dim=1).values,
            "cat_mean": (cos * same).sum(dim=1) / same_count.clamp_min(1),
        }
        invalid = {"cat_max": same_count == 0, "cat_mean": same_count == 0,
                   "last": ~mask[:, 0]}
        for name, values in batch.items():
            values = values.masked_fill(invalid.get(name, count == 0), float("nan"))
            output[name][has[start:start + _BATCH]] = values.cpu().numpy()
    return {f"{prefix}_{name}": values for name, values in output.items()}


@register_block("similarity")
def similarity_block(context: BuildContext) -> FeatureBlock:
    tables = context.tables
    categories = encode_codes(tables.items["category"])
    # One device for the whole block: free memory on the shared card can change between calls.
    where = device()
    text = torch.from_numpy(tables.text.copy()).to(where)
    image = torch.from_numpy(tables.image.copy()).to(where)
    columns: Dict[str, np.ndarray] = {}
    columns.update(_history_similarity(tables, text, "text_sim"))
    columns.update(_history_similarity(tables, image, "image_sim"))
    columns.update(_history_similarity(
        tables, _category_centred(tables.text.copy(), categories, where), "textc_sim"))
    centred = _category_centred(tables.image.copy(), categories, where)
    centred[image.abs().sum(dim=1) == 0] = 0.0
    columns.update(_history_similarity(tables, centred, "imagec_sim"))
    return FeatureBlock(columns=columns)


def _pca(matrix: np.ndarray, components: int, return_state=False):
    values = torch.from_numpy(matrix.copy()).to(device())
    mean = values.mean(dim=0)
    values = values - mean
    covariance = values.T @ values / (values.shape[0] - 1)
    _, vectors = torch.linalg.eigh(covariance.double())
    basis = vectors[:, -components:].flip(1).float()
    reduced = (values @ basis).cpu().numpy()
    if return_state:
        return reduced, {"mean": mean.cpu().tolist(), "basis": basis.cpu().tolist()}
    return reduced


@register_block("content")
def content_block(context: BuildContext) -> FeatureBlock:
    tables = context.tables
    candidate = tables.row_item_index
    columns: Dict[str, np.ndarray] = {}
    state = {}
    for prefix, matrix in (("text", tables.text), ("image", tables.image)):
        reduced, state[prefix] = _pca(matrix, 32, return_state=True)
        reduced = reduced[candidate]
        for i in range(reduced.shape[1]):
            columns[f"{prefix}_pc{i:02d}"] = reduced[:, i].astype(np.float32)
    return FeatureBlock(columns=columns, state=state)


def _deterministic_top(scores: torch.Tensor, k: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-k with ties broken by pool position, identical on every device.

    About 3% of listings share an identical text vector, and listings without a
    photo all get the same centred image vector (hundreds of ties), so plain
    ``topk`` picks arbitrarily.  Scores are rounded to 1e-5 and ties ordered by
    position over the whole pool.
    """
    position = torch.arange(scores.shape[1], device=scores.device, dtype=torch.float64)
    key = torch.round(scores.double() * 1e5) * 1e7 - position
    top = key.topk(min(k, scores.shape[1]), dim=1).indices
    return top, scores.gather(1, top)


def _neighbours(vectors: torch.Tensor, categories: np.ndarray, pool_mask: np.ndarray,
                queries: np.ndarray, k: int) -> Tuple[torch.Tensor, np.ndarray]:
    """For each query item the ``k`` most similar pool items of its category (not itself)."""
    result = torch.full((queries.size, k), -1, dtype=torch.long, device=vectors.device)
    nearest = torch.full((queries.size,), float("nan"), device=vectors.device)
    for code in np.unique(categories[queries]):
        positions = torch.from_numpy(np.flatnonzero(categories[queries] == code)).to(
            vectors.device)
        pool = torch.from_numpy(np.flatnonzero((categories == code) & pool_mask)).to(
            vectors.device)
        if pool.numel() == 0:
            continue
        keys = vectors[pool]
        items = torch.from_numpy(queries).to(vectors.device)
        for start in range(0, positions.numel(), _BATCH):
            where = positions[start:start + _BATCH]
            batch = items[where]
            scores = vectors[batch] @ keys.T
            scores = scores.masked_fill(batch[:, None] == pool[None, :], -2.0)
            found, best = _deterministic_top(scores, k)
            found = torch.where(best > -1.5, pool[found], -1)
            result[where, :found.shape[1]] = found
            nearest[where] = torch.where(best[:, 0] > -1.5, best[:, 0], float("nan"))
    return result, nearest.cpu().numpy()


def _counts_before_hour(context: BuildContext, hours: np.ndarray) -> np.ndarray:
    """``[item, hour, (shows, clicks)]`` over labelled rows of strictly earlier hours."""
    tables = context.tables
    n_hours = int(hours.max()) + 1
    use = context.labelled
    flat = tables.row_item_index[use] * n_hours + hours[use]
    clicks = tables.impressions[TARGET].to_numpy()[use].astype(np.float64)
    size = tables.items.height * n_hours
    counts = np.stack([np.bincount(flat, minlength=size),
                       np.bincount(flat, weights=clicks, minlength=size)], axis=1)
    counts = counts.reshape(tables.items.height, n_hours, 2).astype(np.float32)
    cumulative = counts.cumsum(axis=1)
    return np.concatenate([np.zeros_like(cumulative[:, :1]), cumulative[:, :-1]], axis=1)


def _own_session_labels(context: BuildContext,
                        hours: np.ndarray) -> Dict[int, Tuple[np.ndarray, ...]]:
    """Per hour: (row, item, click) of the row's session labelled in earlier hours."""
    tables = context.tables
    session = tables.impressions["session_id"].rank(method="dense").to_numpy()
    clicks = np.nan_to_num(tables.impressions[TARGET].cast(pl.Float64).to_numpy())
    use = context.labelled
    seen = pl.DataFrame({"session": session[use], "item": tables.row_item_index[use],
                         "seen_hour": hours[use], "click": clicks[use]})
    rows = pl.DataFrame({"session": session, "row": np.arange(session.size), "hour": hours})
    pairs = rows.join(seen, on="session").filter(pl.col("seen_hour") < pl.col("hour"))
    return {int(hour): (part["row"].to_numpy(), part["item"].to_numpy(),
                        part["click"].to_numpy())
            for (hour,), part in pairs.group_by(["hour"])}


def _session_share(neighbours: torch.Tensor, candidates: np.ndarray, rows: np.ndarray,
                   pairs: Tuple[np.ndarray, ...]) -> np.ndarray:
    """``[row, (shows, clicks)]`` that the own session added to the pooled counts."""
    out = np.zeros((rows.size, 2), dtype=np.float32)
    local = np.searchsorted(rows, pairs[0])
    near = neighbours[torch.from_numpy(candidates[local]).to(neighbours.device)]
    own_items = torch.from_numpy(pairs[1].copy()).to(neighbours.device)
    hit = (near == own_items[:, None]).any(dim=1)
    hit = hit.cpu().numpy()
    np.add.at(out[:, 0], local[hit], 1.0)
    np.add.at(out[:, 1], local[hit], pairs[2][hit].astype(np.float32))
    return out


@register_block("knn")
def knn_block(context: BuildContext) -> FeatureBlock:
    """Pooled click rate of the nearest listings over labelled rows of earlier hours.

    Neighbours are searched hour by hour among listings that already had labelled
    impressions then, so the neighbour set itself never looks into the future.
    """
    tables = context.tables
    categories = encode_codes(tables.items["category"])
    candidate = tables.row_item_index
    hours = tables.impressions["ts"].to_numpy().astype(np.int64) // 60
    before = _counts_before_hour(context, hours)
    spaces = (("text", tables.text, (50, 200)), ("image", tables.image, (100,)))
    all_items = np.arange(tables.items.height)
    where = device()
    prepared = [(prefix, _category_centred(matrix.copy(), categories, where), sizes)
                for prefix, matrix, sizes in spaces]
    columns: Dict[str, np.ndarray] = {}
    for prefix, _, sizes in prepared:
        columns[f"knn_{prefix}_top1_sim"] = np.full(candidate.size, np.nan, dtype=np.float32)
        for k in sizes:
            columns[f"knn_{prefix}{k}_ctr"] = np.full(candidate.size, np.nan, dtype=np.float32)
            columns[f"knn_{prefix}{k}_n"] = np.zeros(candidate.size, dtype=np.float32)
    own = _own_session_labels(context, hours)
    wanted = hours if context.focus is None else hours[context.focus]
    for hour in np.unique(wanted):
        counts = before[:, hour]
        total = counts.sum(axis=0)
        if total[0] == 0:
            continue
        rows = np.flatnonzero(hours == hour)
        items = candidate[rows]
        # Remove every earlier labelled impression of the current session from
        # the smoothing prior, not only from the neighbours' pooled counts.
        own_total = np.zeros((rows.size, 2), dtype=np.float64)
        if hour in own:
            pair_rows, _, pair_clicks = own[hour]
            local = np.searchsorted(rows, pair_rows)
            np.add.at(own_total[:, 0], local, 1.0)
            np.add.at(own_total[:, 1], local, pair_clicks)
        other = total.astype(np.float64) - own_total
        prior = np.divide(other[:, 1], other[:, 0],
                          out=np.full(rows.size, 0.095), where=other[:, 0] > 0)
        for prefix, vectors, sizes in prepared:
            # Query every item, not only those of this hour: identical batches make the
            # tie order deterministic, whatever rows happen to be present.
            neighbours, nearest = _neighbours(vectors, categories, counts[:, 0] > 0,
                                              all_items, max(sizes))
            columns[f"knn_{prefix}_top1_sim"][rows] = nearest[items]
            counts_t = torch.from_numpy(counts).to(neighbours.device)
            gathered = counts_t[neighbours.clamp_min(0)] * (neighbours >= 0)[:, :, None]
            for k in sizes:
                pooled = gathered[:, :k].sum(dim=1).cpu().numpy()[items]
                if hour in own:
                    pooled = pooled - _session_share(neighbours[:, :k], items, rows, own[hour])
                columns[f"knn_{prefix}{k}_ctr"][rows] = (
                    (pooled[:, 1] + 20.0 * prior) / (pooled[:, 0] + 20.0))
                columns[f"knn_{prefix}{k}_n"][rows] = np.log1p(pooled[:, 0])
    return FeatureBlock(columns=columns)
