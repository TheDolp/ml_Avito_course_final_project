"""Cheap baselines: one precomputed column as the score, and logistic regression."""

from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from ctr.config import ModelConfig
from ctr.models.base import BaseModel, ModelData, register_model

__all__ = ["ColumnScore", "LogisticModel"]


@register_model("column")
class ColumnScore(BaseModel):
    """Use ``params['column']`` as the predicted probability; nothing is fitted."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.column = cfg.params["column"]

    def fit(self, train: ModelData, valid: Optional[ModelData]) -> None:
        self.fill = float(np.nanmean(train.X[self.column]))

    def predict(self, data: ModelData) -> np.ndarray:
        return data.X[self.column].fillna(self.fill).to_numpy()

    def save(self, directory) -> None:
        import json
        (directory / "model.column.json").write_text(json.dumps({"column": self.column, "fill": self.fill}))


@register_model("logreg")
class LogisticModel(BaseModel):
    """Logistic regression with the usual CTR transforms.

    ``params``: ``columns`` (used as is), ``logit`` (rates), ``log1p`` (counts),
    ``bins`` (column -> edges, one-hot with a separate missing bin) and
    ``onehot`` (categorical columns, rare levels merged).
    """

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.params = dict(cfg.params)
        self.levels: Dict[str, np.ndarray] = {}
        self.pipeline = None

    def _design(self, frame: pd.DataFrame) -> pd.DataFrame:
        parts: Dict[str, np.ndarray] = {}
        for name in self.params.get("columns", ()):
            parts[name] = frame[name].to_numpy(dtype=np.float64)
        for name in self.params.get("logit", ()):
            p = np.clip(frame[name].to_numpy(dtype=np.float64), 1e-4, 1 - 1e-4)
            parts[f"logit_{name}"] = np.log(p / (1 - p))
        for name in self.params.get("log1p", ()):
            parts[f"log_{name}"] = np.log1p(np.maximum(frame[name].to_numpy(dtype=np.float64), 0))
        for name, edges in dict(self.params.get("bins", {})).items():
            values = frame[name].to_numpy(dtype=np.float64)
            index = np.where(np.isnan(values), -1, np.digitize(values, edges))
            for level in range(-1, len(edges) + 1):
                parts[f"{name}_bin{level}"] = (index == level).astype(np.float64)
        for name in self.params.get("onehot", ()):
            values = frame[name].to_numpy()
            for level in self.levels[name]:
                parts[f"{name}={level}"] = (values == level).astype(np.float64)
        return pd.DataFrame(parts)

    def _fit_levels(self, frame: pd.DataFrame) -> None:
        for name in self.params.get("onehot", ()):
            counts = frame[name].value_counts()
            self.levels[name] = counts[counts >= 1000].index.to_numpy()

    def fit(self, train: ModelData, valid: Optional[ModelData]) -> None:
        from sklearn.impute import SimpleImputer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler

        self._fit_levels(train.X)
        self.pipeline = make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
            LogisticRegression(C=float(self.params.get("C", 0.3)), max_iter=3000))
        self.pipeline.fit(self._design(train.X), train.y)
        self.best_iteration = int(self.pipeline[-1].n_iter_[0])

    def predict(self, data: ModelData) -> np.ndarray:
        return self.pipeline.predict_proba(self._design(data.X))[:, 1]

    def save(self, directory) -> None:
        import joblib
        joblib.dump({"pipeline": self.pipeline, "levels": self.levels,
                     "params": self.params}, directory / "model.joblib")

    def feature_importance(self) -> Dict[str, float]:
        names: List[str] = list(self.pipeline[:-1].get_feature_names_out())
        return {n: float(c) for n, c in zip(names, self.pipeline[-1].coef_[0])}
