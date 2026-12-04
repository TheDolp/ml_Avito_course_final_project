"""Turn a feature matrix into GPU tensors for the neural models.

Numeric columns use quantile bin edges (piecewise-linear encoding) fitted on the
training rows; missing values get an indicator.  Categorical values seen fewer
than ``min_count`` times share one out-of-vocabulary index.  Item content
vectors and view histories are stored once and looked up by index.
"""

from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import torch

from ctr.models.base import ModelData

__all__ = ["Batch", "Preprocessor", "ItemStore"]


@dataclass(frozen=True)
class Batch:
    numeric: torch.Tensor        # [n, f]  raw values, NaN replaced by 0
    missing: torch.Tensor        # [n, m]  indicators for columns with NaN
    categorical: torch.Tensor    # [n, c]  vocabulary indices
    item: torch.Tensor           # [n]     position in the item store
    item_vocab: torch.Tensor     # [n]     id-embedding index, 0 = rare/unseen
    history: torch.Tensor        # [n]     row of the history table, -1 if none
    label: torch.Tensor          # [n]


@dataclass(frozen=True)
class ItemStore:
    """Per-item content vectors and per-device histories, already on the device."""

    content: torch.Tensor        # [items, 896] float16, text then image
    history_items: torch.Tensor  # [devices, 30] item positions, -1 padding
    history_hours: torch.Tensor  # [devices, 30]

    @classmethod
    def build(cls, data: ModelData, device: torch.device) -> "ItemStore":
        tables = data.tables
        content = np.concatenate([tables.text, tables.image], axis=1).astype(np.float16)
        return cls(content=torch.from_numpy(content).to(device),
                   history_items=torch.from_numpy(tables.history_items).to(device),
                   history_hours=torch.from_numpy(tables.history_hours).to(device))


class Preprocessor:
    """Fitted on training rows, then applied to any split."""

    def __init__(self, bins: int, min_count: int, id_min_count: int) -> None:
        self.bins = bins
        self.min_count = min_count
        self.id_min_count = id_min_count
        self.numeric_columns: List[str] = []
        self.missing_columns: List[str] = []
        self.categorical_columns: List[str] = []
        self.edges: np.ndarray = np.empty((0, 0))
        self.vocabulary: Dict[str, np.ndarray] = {}
        self.item_vocabulary: np.ndarray = np.empty(0, dtype=np.int64)

    def fit(self, data: ModelData) -> None:
        frame = data.X
        self.categorical_columns = list(data.categorical)
        self.numeric_columns = [c for c in frame.columns if c not in self.categorical_columns]
        values = frame[self.numeric_columns].to_numpy(dtype=np.float32)
        quantiles = np.linspace(0.0, 1.0, self.bins + 1)
        self.edges = np.nanquantile(values, quantiles, axis=0).T.astype(np.float32)
        self.edges = np.nan_to_num(self.edges)
        self.missing_columns = [c for c, has in zip(self.numeric_columns,
                                                    np.isnan(values).any(axis=0)) if has]
        for column in self.categorical_columns:
            counts = frame[column].value_counts()
            self.vocabulary[column] = np.sort(counts[counts >= self.min_count].index.to_numpy())
        items = data.tables.row_item_index[data.rows]
        counts = np.bincount(items, minlength=data.tables.items.height)
        self.item_vocabulary = np.flatnonzero(counts >= self.id_min_count)

    def cardinalities(self) -> List[int]:
        return [len(self.vocabulary[c]) + 1 for c in self.categorical_columns]

    def transform(self, data: ModelData, device: torch.device) -> Batch:
        frame = data.X
        numeric = frame[self.numeric_columns].to_numpy(dtype=np.float32)
        missing = np.isnan(frame[self.missing_columns].to_numpy(dtype=np.float32))
        categorical = np.stack([_lookup(self.vocabulary[c], frame[c].to_numpy())
                                for c in self.categorical_columns], axis=1)
        tables = data.tables
        label = data.y if data.y is not None else np.zeros(len(frame), dtype=np.float32)
        items = tables.row_item_index[data.rows]
        return Batch(
            numeric=torch.from_numpy(np.nan_to_num(numeric)).to(device),
            missing=torch.from_numpy(missing.astype(np.float32)).to(device),
            categorical=torch.from_numpy(categorical).to(device),
            item=torch.from_numpy(items).to(device),
            item_vocab=torch.from_numpy(_lookup(self.item_vocabulary, items)).to(device),
            history=torch.from_numpy(tables.row_history_index[data.rows]).to(device),
            label=torch.from_numpy(np.asarray(label, dtype=np.float32)).to(device))


def _lookup(vocabulary: np.ndarray, values: np.ndarray) -> np.ndarray:
    """1 + position in the sorted vocabulary, or 0 when absent."""
    if vocabulary.size == 0:
        return np.zeros(len(values), dtype=np.int64)
    position = np.searchsorted(vocabulary, values)
    position = np.minimum(position, vocabulary.size - 1)
    return np.where(vocabulary[position] == values, position + 1, 0).astype(np.int64)
