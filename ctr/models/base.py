"""Common model interface and the model registry."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Type

import numpy as np
import pandas as pd

from ctr.data.tables import Tables

__all__ = ["ModelData", "BaseModel", "MODEL_FACTORY", "register_model", "build_model"]


@dataclass(frozen=True)
class ModelData:
    """Feature matrix of one split; ``y`` is ``None`` when labels are unknown.

    ``rows`` are positions in ``Tables.impressions``; sequence models use them to
    look up the candidate item and the view history in ``tables``.
    """

    X: pd.DataFrame
    y: Optional[np.ndarray]
    categorical: List[str]
    rows: np.ndarray
    tables: Optional[Tables] = None


class BaseModel(ABC):
    """Binary classifier returning click probabilities."""

    needs_tables: bool = False

    def __init__(self, cfg: "object") -> None:
        self.cfg = cfg
        self.best_iteration: Optional[int] = None

    @abstractmethod
    def fit(self, train: ModelData, valid: Optional[ModelData]) -> None:
        """Fit on ``train``; use ``valid`` only for early stopping."""

    @abstractmethod
    def predict(self, data: ModelData) -> np.ndarray:
        """Return P(click) for every row."""

    def feature_importance(self) -> Optional[Dict[str, float]]:
        return None

    def save(self, directory: Path) -> None:
        """Persist the fitted model; backends without artefacts do nothing."""


MODEL_FACTORY: Dict[str, Type[BaseModel]] = {}


def register_model(name: str) -> Callable[[Type[BaseModel]], Type[BaseModel]]:
    def decorator(cls: Type[BaseModel]) -> Type[BaseModel]:
        MODEL_FACTORY[name] = cls
        return cls

    return decorator


def build_model(name: str, cfg: object) -> BaseModel:
    if name not in MODEL_FACTORY:
        raise KeyError(f"unknown model {name!r}; registered: {sorted(MODEL_FACTORY)}")
    return MODEL_FACTORY[name](cfg)
