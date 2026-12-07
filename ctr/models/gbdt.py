"""Gradient boosting backends behind the common ``BaseModel`` interface."""

import logging
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from ctr.config import ModelConfig
from ctr.models.base import BaseModel, ModelData, register_model

__all__ = ["LightGBMModel", "CatBoostModel"]

logger = logging.getLogger(__name__)


@register_model("lightgbm")
class LightGBMModel(BaseModel):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.booster = None

    def fit(self, train: ModelData, valid: Optional[ModelData]) -> None:
        import lightgbm as lgb

        params = {
            "objective": "binary", "metric": "auc", "learning_rate": 0.02,
            "num_leaves": 63, "min_data_in_leaf": 200, "feature_fraction": 0.7,
            "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 5.0,
            "verbosity": -1, "num_threads": 12, "seed": self.cfg.seed,
            "max_cat_threshold": 64, "cat_smooth": 20.0, "cat_l2": 20.0,
            **dict(self.cfg.params),
        }
        train_set = lgb.Dataset(train.X, label=train.y, categorical_feature=train.categorical,
                                free_raw_data=False)
        valid_sets, callbacks = [], [lgb.log_evaluation(200)]
        if valid is not None:
            valid_sets = [lgb.Dataset(valid.X, label=valid.y, reference=train_set)]
            callbacks.append(lgb.early_stopping(self.cfg.early_stopping, verbose=False))
        self.booster = lgb.train(params, train_set, num_boost_round=self.cfg.num_rounds,
                                 valid_sets=valid_sets, callbacks=callbacks)
        self.best_iteration = self.booster.best_iteration or self.cfg.num_rounds
        logger.info("lightgbm best_iteration=%d", self.best_iteration)

    def predict(self, data: ModelData) -> np.ndarray:
        return self.booster.predict(data.X, num_iteration=self.best_iteration)

    def feature_importance(self) -> Dict[str, float]:
        gain = self.booster.feature_importance(importance_type="gain")
        return dict(zip(self.booster.feature_name(), (float(v) for v in gain)))

    def save(self, directory: Path) -> None:
        self.booster.save_model(str(directory / "model.lgb.txt"),
                                num_iteration=self.best_iteration)


@register_model("xgboost")
class XGBoostModel(BaseModel):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.booster = None
        self.categories: Dict[str, np.ndarray] = {}

    def _matrix(self, data: ModelData, reference=None):
        import pandas as pd
        import xgboost as xgb

        frame = data.X.copy()
        for column in data.categorical:
            frame[column] = pd.Categorical(frame[column], categories=self.categories[column])
        return xgb.QuantileDMatrix(frame, label=data.y, enable_categorical=True, ref=reference,
                                  nthread=int(self.cfg.params.get("nthread", 6)))

    def fit(self, train: ModelData, valid: Optional[ModelData]) -> None:
        import xgboost as xgb

        for column in train.categorical:
            self.categories[column] = np.unique(train.X[column].to_numpy())
        params = {
            "objective": "binary:logistic", "eval_metric": "auc", "device": "cuda",
            "tree_method": "hist", "learning_rate": 0.02, "max_depth": 7,
            "min_child_weight": 50, "subsample": 0.8, "colsample_bytree": 0.6,
            "reg_lambda": 5.0, "max_cat_to_onehot": 4, "max_cat_threshold": 64,
            "seed": self.cfg.seed, "nthread": 6, **dict(self.cfg.params),
        }
        self.params = params
        train_matrix = self._matrix(train)
        evals = []
        callbacks = []
        if valid is not None:
            evals = [(self._matrix(valid, train_matrix), "val")]
            callbacks = [xgb.callback.EarlyStopping(rounds=self.cfg.early_stopping,
                                                    save_best=False, maximize=True)]
        self.booster = xgb.train(params, train_matrix, num_boost_round=self.cfg.num_rounds,
                                 evals=evals, callbacks=callbacks, verbose_eval=200)
        if valid is not None:
            self.best_iteration = self.booster.best_iteration + 1
        else:
            self.best_iteration = self.cfg.num_rounds
        logger.info("xgboost best_iteration=%d", self.best_iteration)

    def predict(self, data: ModelData) -> np.ndarray:
        import pandas as pd
        import xgboost as xgb

        frame = data.X.copy()
        for column in data.categorical:
            frame[column] = pd.Categorical(frame[column], categories=self.categories[column])
        matrix = xgb.DMatrix(frame, enable_categorical=True,
                             nthread=int(self.cfg.params.get("nthread", 6)))
        return self.booster.predict(matrix, iteration_range=(0, self.best_iteration))

    def feature_importance(self) -> Dict[str, float]:
        return {k: float(v) for k, v in self.booster.get_score(importance_type="total_gain").items()}

    def save(self, directory: Path) -> None:
        self.booster[: self.best_iteration].save_model(str(directory / "model.xgb.json"))
        np.savez(directory / "categories.npz", **self.categories)


@register_model("catboost")
class CatBoostModel(BaseModel):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.model = None

    def _pool(self, data: ModelData):
        from catboost import Pool

        frame = data.X.copy()
        for column in data.categorical:
            frame[column] = frame[column].astype(str)
        return Pool(frame, label=data.y, cat_features=data.categorical)

    def fit(self, train: ModelData, valid: Optional[ModelData]) -> None:
        from catboost import CatBoostClassifier

        params = {
            "iterations": self.cfg.num_rounds, "learning_rate": 0.03, "depth": 7,
            "l2_leaf_reg": 6.0, "loss_function": "Logloss", "eval_metric": "AUC",
            "random_seed": self.cfg.seed, "task_type": "GPU", "devices": "0",
            "border_count": 128, "metric_period": 50, "verbose": 200,
            "allow_writing_files": False, "max_ctr_complexity": 2,
            # CatBoost grabs 95% of free memory by default; the GPUs are shared.
            "gpu_ram_part": 0.35,
            **dict(self.cfg.params),
        }
        if valid is not None:
            params["early_stopping_rounds"] = self.cfg.early_stopping
        self.model = CatBoostClassifier(**params)
        eval_set = self._pool(valid) if valid is not None else None
        self.model.fit(self._pool(train), eval_set=eval_set, use_best_model=valid is not None)
        best = self.model.get_best_iteration()
        self.best_iteration = (params["iterations"] - 1 if best is None else best) + 1
        logger.info("catboost best_iteration=%d", self.best_iteration)

    def predict(self, data: ModelData) -> np.ndarray:
        return self.model.predict_proba(self._pool(data))[:, 1]

    def feature_importance(self) -> Dict[str, float]:
        names = self.model.feature_names_
        values = self.model.get_feature_importance()
        return dict(zip(names, (float(v) for v in values)))

    def save(self, directory: Path) -> None:
        self.model.save_model(str(directory / "model.cbm"))
