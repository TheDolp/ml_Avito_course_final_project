"""Feature-block registry.

A block receives the loaded tables, a mask of rows whose labels may be used and
the time block of every row, and returns columns aligned with
``tables.impressions``.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

from ctr.data.tables import Tables

__all__ = ["BuildContext", "FeatureBlock", "BLOCKS", "register_block", "time_blocks"]


def time_blocks(tables: Tables) -> np.ndarray:
    """0 and 1 for the two train days, 2 for val, 3 for test."""
    split = tables.impressions["split"].to_numpy()
    day = tables.impressions["day_index"].to_numpy().astype(np.int64)
    return np.where(split == "train", day, np.where(split == "val", 2, 3))


@dataclass(frozen=True)
class BuildContext:
    """``labelled[i]`` is True when the label of row ``i`` may feed statistics.

    ``focus`` may restrict expensive blocks to the hours of the given rows (used
    by the look-ahead tests; other rows are then left as defaults).
    """

    tables: Tables
    labelled: np.ndarray
    blocks: np.ndarray
    focus: Optional[np.ndarray] = None


@dataclass(frozen=True)
class FeatureBlock:
    columns: Dict[str, np.ndarray]
    categorical: List[str] = field(default_factory=list)
    state: dict = field(default_factory=dict)


BlockFunction = Callable[[BuildContext], FeatureBlock]

BLOCKS: Dict[str, BlockFunction] = {}


def register_block(name: str) -> Callable[[BlockFunction], BlockFunction]:
    def decorator(function: BlockFunction) -> BlockFunction:
        BLOCKS[name] = function
        return function

    return decorator
