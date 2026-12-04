"""Exponential moving average of weights, evaluated instead of the raw weights.

Per-step weights of small CTR networks are noisy (validation AUC swings by about
0.002 between checks), which also biases "pick the best check" selection.
"""

from contextlib import contextmanager
from typing import Iterator

import torch
from torch import nn

__all__ = ["WeightAverage"]


class WeightAverage:
    def __init__(self, module: nn.Module, decay: float) -> None:
        self.module = module
        self.decay = decay
        self.updates = 0
        self.shadow = {key: value.detach().clone()
                       for key, value in module.state_dict().items()
                       if value.dtype.is_floating_point}

    @torch.no_grad()
    def update(self) -> None:
        self.updates += 1
        # Short warm-up so that the random initialisation does not linger.
        decay = min(self.decay, self.updates / (self.updates + 10))
        state = self.module.state_dict()
        for key, value in self.shadow.items():
            value.lerp_(state[key], 1.0 - decay)

    @contextmanager
    def applied(self) -> Iterator[None]:
        """Temporarily load the averaged weights into the module."""
        state = self.module.state_dict()
        backup = {key: state[key].detach().clone() for key in self.shadow}
        self.module.load_state_dict(self.shadow, strict=False)
        try:
            yield
        finally:
            self.module.load_state_dict(backup, strict=False)

    def commit(self) -> None:
        self.module.load_state_dict(self.shadow, strict=False)
