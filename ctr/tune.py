"""Optuna search for XGBoost on the ``tune`` split (last hours of train, not val).

Run: ``python -m ctr.tune --data-dir <raw> --exp g6_knn --trials 30``
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict

import numpy as np
import optuna
import pandas as pd
import xgboost as xgb

from ctr.config import PathsConfig
from ctr.experiments import EXPERIMENTS
from ctr.features.assemble import load_matrix, mode_masks, feature_signature

__all__ = ["tune_xgboost"]

logger = logging.getLogger(__name__)


def _frame(matrix, mask: np.ndarray, categories: Dict[str, np.ndarray]) -> pd.DataFrame:
    frame = matrix.X.loc[mask].reset_index(drop=True)
    for column, levels in categories.items():
        frame[column] = pd.Categorical(frame[column], categories=levels)
    return frame


def tune_xgboost(paths: PathsConfig, experiment: str, trials: int, seed: int = 0) -> Dict:
    config = EXPERIMENTS[experiment]
    matrix = load_matrix(paths, "tune", config.blocks, config.drop)
    _, fit, valid = mode_masks(matrix.meta, "tune")
    labels = matrix.meta["clicked"].fill_null(0).to_numpy().astype(np.float32)
    categories = {c: np.unique(matrix.X.loc[fit, c].to_numpy()) for c in matrix.categorical}
    train_matrix = xgb.QuantileDMatrix(_frame(matrix, fit, categories), labels[fit],
                                       enable_categorical=True, nthread=6)
    valid_matrix = xgb.QuantileDMatrix(_frame(matrix, valid, categories), labels[valid],
                                       enable_categorical=True, ref=train_matrix, nthread=6)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary:logistic", "eval_metric": "auc", "device": "cuda",
            "tree_method": "hist", "seed": seed, "nthread": 6, "max_cat_to_onehot": 4,
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.05, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 9),
            "min_child_weight": trial.suggest_float("min_child_weight", 5, 500, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.25, 0.9),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 50, log=True),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10, log=True),
            "max_cat_threshold": trial.suggest_int("max_cat_threshold", 8, 128, log=True),
        }
        booster = xgb.train(params, train_matrix, num_boost_round=6000,
                            evals=[(valid_matrix, "valid")], early_stopping_rounds=150,
                            verbose_eval=False)
        trial.set_user_attr("rounds", booster.best_iteration + 1)
        return float(booster.best_score)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    out = paths.run_dir / "tune"
    out.mkdir(parents=True, exist_ok=True)
    signature = feature_signature(paths, "tune", config.blocks, config.drop)
    study = optuna.create_study(direction="maximize", study_name=f"{experiment}-{signature[:16]}-seed{seed}",
                                storage=f"sqlite:///{(out / 'studies.sqlite3').resolve()}",
                                load_if_exists=True, sampler=optuna.samplers.TPESampler(seed=seed))
    study.set_user_attr("feature_signature", signature)
    study.set_user_attr("fit_rows", int(fit.sum()))
    study.set_user_attr("valid_rows", int(valid.sum()))
    # Start from the hand-set defaults so the search never ends up below them.
    if not study.trials:
        study.enqueue_trial({"learning_rate": 0.02, "max_depth": 7, "min_child_weight": 50,
                         "subsample": 0.8, "colsample_bytree": 0.6, "reg_lambda": 5.0,
                         "reg_alpha": 1e-3, "max_cat_threshold": 64})
    for _ in range(trials):
        study.optimize(objective, n_trials=1)
        trial = study.trials[-1]
        study.trials_dataframe().to_csv(out / f"{experiment}_trials.csv", index=False)
        logger.info("trial %d: auc=%.5f rounds=%d best=%.5f %s", trial.number, trial.value,
                    trial.user_attrs["rounds"], study.best_value, json.dumps(trial.params))
    study.trials_dataframe().to_csv(out / f"{experiment}_trials.csv", index=False)
    best = {"experiment": experiment, "feature_signature": signature, "seed": seed, "tune_auc": study.best_value, "params": study.best_params,
            "rounds": study.best_trial.user_attrs["rounds"],
            "default_auc": study.trials[0].value, "trials": len(study.trials),
            "study_name": study.study_name}
    out = paths.run_dir / "tune"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{experiment}_xgb.json").write_text(json.dumps(best, indent=2))
    return best


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--exp", default="g6_knn")
    parser.add_argument("--trials", type=int, default=30)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = PathsConfig(data_dir=args.data_dir, work_dir=args.work_dir)
    logger.info("best: %s", json.dumps(tune_xgboost(paths, args.exp, args.trials)))


if __name__ == "__main__":
    main()
