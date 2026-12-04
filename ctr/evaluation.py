"""ROC-AUC, segment AUC and a paired Poisson bootstrap clustered by device.

Rows of one device are correlated, so the bootstrap resamples devices, not rows.
"""

from dataclasses import dataclass
from typing import Dict, Mapping

import numpy as np
from sklearn.metrics import roc_auc_score

__all__ = ["BootstrapResult", "auc", "segment_auc", "paired_bootstrap"]


@dataclass(frozen=True)
class BootstrapResult:
    """AUC difference ``candidate - baseline`` with a percentile interval."""

    delta: float
    low: float
    high: float
    share_positive: float

    def as_dict(self) -> Dict[str, float]:
        return {"delta": self.delta, "ci_low": self.low, "ci_high": self.high,
                "share_positive": self.share_positive}


def auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    return float(roc_auc_score(y_true, y_score))


class _SortedScores:
    """Weighted ROC-AUC in O(n) after sorting once; ties count one half."""

    def __init__(self, y_true: np.ndarray, y_score: np.ndarray) -> None:
        self.order = np.argsort(y_score, kind="mergesort")
        ordered = y_score[self.order]
        self.starts = np.flatnonzero(np.r_[True, ordered[1:] != ordered[:-1]])
        self.positive = y_true[self.order].astype(np.float64)

    def __call__(self, weights: np.ndarray) -> float:
        w = weights[self.order]
        positives = np.add.reduceat(w * self.positive, self.starts)
        negatives = np.add.reduceat(w * (1.0 - self.positive), self.starts)
        below = np.cumsum(negatives) - negatives
        return float(np.dot(positives, below + 0.5 * negatives)
                     / (positives.sum() * negatives.sum()))


def segment_auc(y_true: np.ndarray, y_score: np.ndarray,
                segments: Mapping[str, np.ndarray]) -> Dict[str, float]:
    """AUC inside each boolean mask; masks with a single class are skipped."""
    result: Dict[str, float] = {}
    for name, mask in segments.items():
        labels = y_true[mask]
        if labels.size == 0 or labels.min() == labels.max():
            continue
        result[name] = auc(labels, y_score[mask])
    return result


def paired_bootstrap(y_true: np.ndarray, baseline: np.ndarray, candidate: np.ndarray,
                     groups: np.ndarray, n_boot: int = 200, seed: int = 0) -> BootstrapResult:
    """Poisson bootstrap over ``groups`` of the AUC difference of two score vectors."""
    rng = np.random.default_rng(seed)
    _, codes = np.unique(groups, return_inverse=True)
    n_groups = int(codes.max()) + 1
    score_base, score_new = _SortedScores(y_true, baseline), _SortedScores(y_true, candidate)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        weights = rng.poisson(1.0, size=n_groups)[codes].astype(np.float64)
        deltas[i] = score_new(weights) - score_base(weights)
    point = auc(y_true, candidate) - auc(y_true, baseline)
    return BootstrapResult(delta=point,
                           low=float(np.quantile(deltas, 0.025)),
                           high=float(np.quantile(deltas, 0.975)),
                           share_positive=float((deltas > 0).mean()))
