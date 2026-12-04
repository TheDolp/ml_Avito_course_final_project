"""Blend finished runs and write the two submission files.

Predictions are averaged in logit space: seeds within a model first, then the
models with equal weights (nothing is tuned on val).  The blend is mapped to
probabilities with Platt scaling fitted on val.
Val scores come from models fitted on train, test scores from the same models
refitted on train+val.

Run: ``python -m ctr.submit --data-dir <raw> --val-runs a b --test-runs a b --out out``
"""

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Dict, List, Mapping, Sequence, Tuple

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression

from ctr.config import PathsConfig
from ctr.evaluation import auc

__all__ = ["family_blend", "blend_logits", "fit_platt", "write_submission"]

logger = logging.getLogger(__name__)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p.astype(np.float64), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def family_blend(logits: Mapping[str, np.ndarray]) -> np.ndarray:
    """Average seeds within a model, then give every model the same weight."""
    families: Dict[str, List[np.ndarray]] = {}
    for run, values in logits.items():
        families.setdefault(re.sub(r"_seed\d+$", "", run), []).append(values)
    return np.mean([np.mean(members, axis=0) for members in families.values()], axis=0)


def blend_logits(paths: PathsConfig, mode: str, runs: Sequence[str]) -> np.ndarray:
    """Blended logit of the runs (``val_pred`` for train, else ``test_pred``)."""
    name = "val_pred.npy" if mode == "val" else "test_pred.npy"
    folder = "train" if mode == "val" else "train_val"
    return family_blend({run: _logit(np.load(paths.run_dir / folder / run / name))
                         for run in runs})


def fit_platt(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    model = LogisticRegression(C=1e6, max_iter=1000)
    model.fit(scores.reshape(-1, 1), labels)
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def _calibrate(scores: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(slope * scores + intercept)))


def write_submission(template: Path, row_ids: Sequence[str], values: np.ndarray,
                     target: Path) -> None:
    """Fill ``click_probability`` for the template's rows, keeping its row order."""
    order = pl.read_csv(template).select("row_id").with_row_index("__order")
    table = pl.DataFrame({"row_id": row_ids, "click_probability": values})
    joined = order.join(table, on="row_id", how="left").sort("__order")
    if joined["click_probability"].null_count() or joined.height != len(row_ids):
        raise ValueError(f"{template.name}: rows do not match the predictions")
    joined.select("row_id", "click_probability").write_csv(target, float_precision=8)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--val-runs", nargs="+", required=True)
    parser.add_argument("--test-runs", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("submission"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = PathsConfig(data_dir=args.data_dir, work_dir=args.work_dir)
    meta = pl.read_parquet(paths.cache_dir / "impressions.parquet",
                           columns=["row_id", "split", "clicked"])
    val = meta.filter(pl.col("split") == "val")
    test = meta.filter(pl.col("split") == "test")
    y = val["clicked"].to_numpy().astype(np.int8)

    val_scores = blend_logits(paths, "val", args.val_runs)
    slope, intercept = fit_platt(val_scores, y)
    val_prob = _calibrate(val_scores, slope, intercept)
    test_prob = _calibrate(blend_logits(paths, "test", args.test_runs), slope, intercept)

    args.out.mkdir(parents=True, exist_ok=True)
    write_submission(args.data_dir / "val_predictions.csv", val["row_id"].to_list(), val_prob,
                     args.out / "val_predictions.csv")
    write_submission(args.data_dir / "sample_submission.csv", test["row_id"].to_list(), test_prob,
                     args.out / "sample_submission.csv")
    report: Dict[str, object] = {
        "val_auc": auc(y, val_prob), "platt": [slope, intercept],
        "val_runs": args.val_runs, "test_runs": args.test_runs,
        "val_mean_probability": float(val_prob.mean()), "val_ctr": float(y.mean()),
        "test_mean_probability": float(test_prob.mean()),
    }
    (args.out / "submission.json").write_text(json.dumps(report, indent=2))
    logger.info("val_auc=%.5f mean p(val)=%.4f p(test)=%.4f", report["val_auc"],
                report["val_mean_probability"], report["test_mean_probability"])


if __name__ == "__main__":
    main()
