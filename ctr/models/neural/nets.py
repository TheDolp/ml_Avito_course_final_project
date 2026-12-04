"""CTR networks sharing one input layer: MLP, DCN-v2, FinalMLP-style and TabM."""

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
from torch import nn

from ctr.models.neural.data import Batch, ItemStore
from ctr.models.neural.layers import (BatchEnsembleLinear, CrossNetwork, PiecewiseLinear,
                                      TargetAttention, mlp)

__all__ = ["NetConfig", "CTRNet"]

_TEXT_WIDTH, _IMAGE_WIDTH = 384, 512


@dataclass(frozen=True)
class NetConfig:
    arch: str                      # "mlp" | "dcn" | "final" | "tabm"
    edges: np.ndarray              # [numeric, bins+1]
    n_missing: int
    cardinalities: Tuple[int, ...]
    n_items: int
    emb_dim: int = 8
    ple_width: int = 8
    content_dim: int = 32
    hidden: Tuple[int, ...] = (400, 400, 200)
    dropout: float = 0.2
    cross_layers: int = 3
    cross_rank: int = 64
    members: int = 32
    use_id: bool = True
    use_content: bool = True
    use_history: bool = False
    id_dropout: float = 0.0


class _Content(nn.Module):
    """Separate projections of the frozen text and image vectors."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.text = nn.Sequential(nn.LayerNorm(_TEXT_WIDTH), nn.Linear(_TEXT_WIDTH, width),
                                  nn.SiLU())
        self.image = nn.Sequential(nn.LayerNorm(_IMAGE_WIDTH), nn.Linear(_IMAGE_WIDTH, width),
                                   nn.SiLU())

    def forward(self, content: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.text(content[..., :_TEXT_WIDTH]),
                          self.image(content[..., _TEXT_WIDTH:])], dim=-1)


class _Inputs(nn.Module):
    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.numeric = PiecewiseLinear(cfg.edges, cfg.ple_width)
        self.categorical = nn.ModuleList(
            nn.Embedding(size, min(cfg.emb_dim, size)) for size in cfg.cardinalities)
        width = cfg.edges.shape[0] * cfg.ple_width + cfg.n_missing
        width += sum(e.embedding_dim for e in self.categorical)
        if cfg.use_id:
            self.item = nn.Embedding(cfg.n_items, 2 * cfg.emb_dim)
            nn.init.normal_(self.item.weight, std=0.01)
            width += self.item.embedding_dim
        if cfg.use_content or cfg.use_history:
            self.project = _Content(cfg.content_dim)
        if cfg.use_content:
            width += 2 * cfg.content_dim
        if cfg.use_history:
            token = 2 * cfg.content_dim
            self.recency = nn.Embedding(30, token)
            nn.init.normal_(self.recency.weight, std=0.01)
            self.empty = nn.Parameter(torch.randn(token) * 0.01)
            self.attention = TargetAttention(token, extra=2)
            width += 2 * token + 2
        self.width = width

    def _history(self, batch: Batch, store: ItemStore, query: torch.Tensor) -> List[torch.Tensor]:
        n = batch.history.shape[0]
        out = self.empty.to(query.dtype).expand(n, -1).clone()
        count = torch.zeros(n, 1, device=query.device, dtype=query.dtype)
        has = batch.history >= 0
        if has.any():
            items = store.history_items[batch.history[has]]
            length = int((items >= 0).sum(dim=1).max())
            items = items[:, :length]
            mask = items >= 0
            content = store.content[items.clamp_min(0)].float()
            target = store.content[batch.item[has]].float()
            side = torch.stack([
                torch.einsum("nd,nhd->nh", target[:, :_TEXT_WIDTH], content[..., :_TEXT_WIDTH]),
                torch.einsum("nd,nhd->nh", target[:, _TEXT_WIDTH:], content[..., _TEXT_WIDTH:]),
            ], dim=-1)
            keys = self.project(content) + self.recency.weight[:length]
            attended = self.attention(query[has], keys, mask.to(query.dtype), side)
            out[has] = attended.to(out.dtype)
            count[has] = torch.log1p(mask.sum(dim=1, keepdim=True).float()).to(count.dtype)
        return [out, out * query, count, has.to(query.dtype)[:, None]]

    def forward(self, batch: Batch, store: ItemStore) -> torch.Tensor:
        parts = [self.numeric(batch.numeric), batch.missing]
        parts += [emb(batch.categorical[:, i]) for i, emb in enumerate(self.categorical)]
        if self.cfg.use_id:
            ids = batch.item_vocab
            if self.training and self.cfg.id_dropout > 0:
                ids = ids * (torch.rand(ids.shape, device=ids.device) >= self.cfg.id_dropout)
            parts.append(self.item(ids))
        if self.cfg.use_content or self.cfg.use_history:
            query = self.project(store.content[batch.item].float())
            if self.cfg.use_content:
                parts.append(query)
            if self.cfg.use_history:
                parts += self._history(batch, store, query)
        return torch.cat([p.float() for p in parts], dim=1)


class CTRNet(nn.Module):
    """Returns logits of shape ``[batch, members]`` (members = 1 except for TabM)."""

    def __init__(self, cfg: NetConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.inputs = _Inputs(cfg)
        width, hidden = self.inputs.width, cfg.hidden
        if cfg.arch == "mlp":
            self.deep = mlp(width, hidden, cfg.dropout)
            self.head = nn.Linear(hidden[-1], 1)
        elif cfg.arch == "dcn":
            self.cross = CrossNetwork(width, cfg.cross_layers, cfg.cross_rank)
            self.deep = mlp(width, hidden, cfg.dropout)
            self.head = nn.Linear(width + hidden[-1], 1)
        elif cfg.arch == "final":
            self.gates = nn.ModuleList(
                nn.Sequential(nn.Linear(width, 128), nn.SiLU(), nn.Linear(128, width),
                              nn.Sigmoid()) for _ in range(2))
            self.streams = nn.ModuleList(mlp(width, hidden, cfg.dropout) for _ in range(2))
            self.linear = nn.Linear(2 * hidden[-1], 1)
            self.bilinear = nn.Bilinear(hidden[-1], hidden[-1], 1, bias=False)
        elif cfg.arch == "tabm":
            sizes = (width, *hidden)
            self.layers = nn.ModuleList(
                BatchEnsembleLinear(a, b, cfg.members, random_input=i == 0)
                for i, (a, b) in enumerate(zip(sizes[:-1], sizes[1:])))
            self.drop = nn.Dropout(cfg.dropout)
            self.head = BatchEnsembleLinear(sizes[-1], 1, cfg.members)
        else:
            raise ValueError(f"unknown architecture {cfg.arch!r}")

    def forward(self, batch: Batch, store: ItemStore) -> torch.Tensor:
        x = self.inputs(batch, store)
        arch = self.cfg.arch
        if arch == "mlp":
            return self.head(self.deep(x))
        if arch == "dcn":
            return self.head(torch.cat([self.cross(x), self.deep(x)], dim=1))
        if arch == "final":
            a, b = (stream(2 * gate(x) * x) for gate, stream in zip(self.gates, self.streams))
            return self.linear(torch.cat([a, b], dim=1)) + self.bilinear(a, b)
        h = x[:, None, :].expand(-1, self.cfg.members, -1)
        for layer in self.layers:
            h = self.drop(torch.relu(layer(h)))
        return self.head(h).squeeze(-1)
