"""Building blocks: piecewise-linear encoding, cross layers, BatchEnsemble, DIN."""

from typing import Sequence

import numpy as np
import torch
from torch import nn

__all__ = ["PiecewiseLinear", "CrossNetwork", "BatchEnsembleLinear", "TargetAttention", "mlp"]


class PiecewiseLinear(nn.Module):
    """Quantile-based encoding of numeric features (Gorishniy et al., 2022)."""

    def __init__(self, edges: np.ndarray, width: int) -> None:
        super().__init__()
        low = torch.from_numpy(edges[:, :-1].copy())
        step = torch.from_numpy(np.diff(edges, axis=1).copy())
        self.register_buffer("low", low)
        self.register_buffer("scale", torch.where(step > 0, 1.0 / step.clamp_min(1e-12), 0.0))
        self.weight = nn.Parameter(torch.randn(edges.shape[0], edges.shape[1] - 1, width) * 0.05)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        encoded = ((values[:, :, None] - self.low) * self.scale).clamp(0.0, 1.0)
        return torch.einsum("nfb,fbw->nfw", encoded, self.weight).flatten(1)


class CrossNetwork(nn.Module):
    """DCN-v2 cross layers with a low-rank weight matrix."""

    def __init__(self, width: int, layers: int, rank: int) -> None:
        super().__init__()
        self.down = nn.ModuleList(nn.Linear(width, rank, bias=False) for _ in range(layers))
        self.up = nn.ModuleList(nn.Linear(rank, width) for _ in range(layers))

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        x = x0
        for down, up in zip(self.down, self.up):
            x = x0 * up(down(x)) + x
        return x


class BatchEnsembleLinear(nn.Module):
    """Shared weight with per-member rank-1 input and output scalings (TabM).

    Only the very first input scaling starts random (+-1); every other adapter
    starts at 1, as in TabM.
    """

    def __init__(self, in_width: int, out_width: int, members: int,
                 random_input: bool = False) -> None:
        super().__init__()
        self.linear = nn.Linear(in_width, out_width, bias=False)
        r = (torch.randint(0, 2, (members, in_width)).float() * 2 - 1 if random_input
             else torch.ones(members, in_width))
        self.r = nn.Parameter(r)
        self.s = nn.Parameter(torch.ones(members, out_width))
        self.bias = nn.Parameter(torch.zeros(members, out_width))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [n, members, in]
        return self.linear(x * self.r) * self.s + self.bias


class TargetAttention(nn.Module):
    """DIN-style attention of the candidate over the viewed items."""

    def __init__(self, width: int, extra: int = 0, hidden: int = 64) -> None:
        super().__init__()
        self.score = nn.Sequential(nn.Linear(4 * width + extra, hidden), nn.PReLU(),
                                   nn.Linear(hidden, 1))

    def forward(self, query: torch.Tensor, keys: torch.Tensor, mask: torch.Tensor,
                side: torch.Tensor) -> torch.Tensor:
        # query [n, d], keys [n, h, d], mask [n, h], side [n, h, extra]
        expanded = query[:, None, :].expand_as(keys)
        inputs = torch.cat([expanded, keys, expanded - keys, expanded * keys, side], dim=-1)
        weights = torch.sigmoid(self.score(inputs).squeeze(-1)) * mask
        # Sum without softmax, as in DIN, normalised by the number of views.
        return (weights[:, :, None] * keys).sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1)


def mlp(in_width: int, hidden: Sequence[int], dropout: float) -> nn.Sequential:
    layers = []
    width = in_width
    for size in hidden:
        layers += [nn.Linear(width, size), nn.BatchNorm1d(size), nn.SiLU(), nn.Dropout(dropout)]
        width = size
    return nn.Sequential(*layers)
