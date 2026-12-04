"""Explain an XGBoost run (exact TreeSHAP) and measure its scoring latency.

Writes the global mean |SHAP| of val rows, a few per-row explanations and the
time to score one request's candidates on a single CPU thread.

Run: ``python -m ctr.explain --data-dir <raw> --run g6_knn --out results``
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import xgboost as xgb

from ctr.config import PathsConfig
from ctr.experiments import EXPERIMENTS
from ctr.features.assemble import load_matrix, row_mask, MODES

__all__ = ["load_booster", "explain_run"]

logger = logging.getLogger(__name__)

_SAMPLE = 20000
_CANDIDATES = 20


def load_booster(directory: Path) -> xgb.Booster:
    booster = xgb.Booster()
    booster.load_model(str(directory / "model.xgb.json"))
    return booster


def _frame(frame: pd.DataFrame, categories: Dict[str, np.ndarray]) -> pd.DataFrame:
    frame = frame.copy()
    for column, levels in categories.items():
        frame[column] = pd.Categorical(frame[column], categories=levels)
    return frame


def _codes(frame: pd.DataFrame) -> np.ndarray:
    """The model's native input: category codes instead of pandas categoricals."""
    columns = [frame[c].cat.codes.where(frame[c].cat.codes >= 0) if frame[c].dtype == "category"
               else frame[c] for c in frame.columns]
    return np.column_stack([np.asarray(c, dtype=np.float32) for c in columns])


def _percentiles(booster: xgb.Booster, data, repeats: int) -> Dict[str, float]:
    rng = np.random.default_rng(0)
    timings = []
    for _ in range(repeats):
        start = rng.integers(0, len(data) - _CANDIDATES)
        part = data[start:start + _CANDIDATES]
        began = time.perf_counter()
        booster.inplace_predict(part, validate_features=False)
        timings.append((time.perf_counter() - began) * 1000.0)
    return {"p50_ms": float(np.percentile(timings, 50)),
            "p99_ms": float(np.percentile(timings, 99))}


def _latency(booster: xgb.Booster, frame: pd.DataFrame, repeats: int = 200) -> Dict[str, object]:
    """One CPU thread, one request of ``_CANDIDATES`` listings, features already built."""
    booster.set_param({"device": "cpu", "nthread": 1})
    codes = _codes(frame)
    same = np.allclose(booster.inplace_predict(frame.iloc[:1000], validate_features=False),
                       booster.inplace_predict(codes[:1000], validate_features=False),
                       atol=1e-6)
    report: Dict[str, object] = {"candidates": _CANDIDATES,
                                 "dataframe": _percentiles(booster, frame, repeats)}
    if same:
        report["encoded_array"] = _percentiles(booster, codes, repeats)
    else:
        logger.warning("encoded input disagrees with dataframe input; not reported")
    return report


def explain_run(paths: PathsConfig, run: str, out: Path, examples: int = 3) -> None:
    directory = paths.run_dir / "train" / run
    result = json.loads((directory / "result.json").read_text())
    experiment = EXPERIMENTS[result["experiment"]]
    matrix = load_matrix(paths, "train", experiment.blocks, experiment.drop)
    valid = np.flatnonzero(row_mask(matrix.meta, MODES["train"].valid))
    rng = np.random.default_rng(0)
    sample = np.sort(rng.choice(valid, size=min(_SAMPLE, valid.size), replace=False))
    stored = np.load(directory / "categories.npz")
    categories = {name: stored[name] for name in stored.files}
    booster = load_booster(directory)
    frame = _frame(matrix.X.iloc[sample].reset_index(drop=True), categories)
    matrix_frame = xgb.DMatrix(frame, enable_categorical=True)
    try:
        booster.set_param({"device": "cuda"})
        contributions = booster.predict(matrix_frame, pred_contribs=True)
    except xgb.core.XGBoostError:
        logger.warning("GPU TreeSHAP unavailable, using CPU")
        booster.set_param({"device": "cpu"})
        contributions = booster.predict(matrix_frame, pred_contribs=True)
    names: List[str] = list(frame.columns)
    mean_abs = np.abs(contributions[:, :-1]).mean(axis=0)
    table = (pd.DataFrame({"feature": names, "mean_abs_shap": mean_abs})
             .sort_values("mean_abs_shap", ascending=False))
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"shap_{run}.csv", index=False, float_format="%.6f")

    rows = []
    scores = contributions.sum(axis=1)
    for index in np.argsort(scores)[[0, len(scores) // 2, -1]][:examples]:
        order = np.argsort(-np.abs(contributions[index, :-1]))[:5]
        rows.append({
            "row_id": matrix.meta["row_id"][int(sample[index])],
            "probability": float(1.0 / (1.0 + np.exp(-scores[index]))),
            "top": [{"feature": names[j],
                     "value": None if pd.isna(frame.iloc[index, j]) else str(frame.iloc[index, j]),
                     "shap": float(contributions[index, j])} for j in order],
        })
    report = {"run": run, "examples": rows, "latency": _latency(booster, frame)}
    (out / f"explain_{run}.json").write_text(json.dumps(report, indent=2, ensure_ascii=False))
    logger.info("top features: %s", ", ".join(table["feature"].head(10)))
    logger.info("latency: %s", report["latency"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--run", required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    explain_run(PathsConfig(data_dir=args.data_dir, work_dir=args.work_dir), args.run, args.out)


if __name__ == "__main__":
    main()
