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
from ctr.provenance import digest_file, read_json


def prediction_manifest(paths, mode, runs):
    """Bind calibration to exact run metadata, predictions and row ordering."""
    split = "val" if mode == "train" else "test"
    return {run: {name: digest_file(paths.run_dir / mode / run / name)
                  for name in ("result.json", f"{split}_pred.npy", f"{split}_rows.parquet")}
            for run in runs}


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


def blend_logits(paths: PathsConfig, mode: str, runs: Sequence[str], row_ids=None) -> np.ndarray:
    """Blended logit of the runs (``val_pred`` for train, else ``test_pred``)."""
    name = "val_pred.npy" if mode == "val" else "test_pred.npy"
    folder = "train" if mode == "val" else "train_val"
    if not runs or len(set(runs)) != len(runs):
        raise ValueError("Ensemble members must be nonempty and unique")
    from ctr.features.assemble import build_blocks, feature_signature
    logits = {}
    checked = set()
    for run in runs:
        directory = paths.run_dir / folder / run
        result = read_json(directory / "result.json")
        if not result or "feature_signature" not in result:
            raise ValueError(f"{run}: missing provenance; retrain the run")
        key = tuple(result["blocks"])
        if key not in checked:
            build_blocks(paths, folder, key)
            checked.add(key)
        if feature_signature(paths, folder, key, result.get("drop", [])) != result["feature_signature"]:
            raise ValueError(f"{run}: stale features; retrain the run")
        ids = pl.read_parquet(directory / ("val_rows.parquet" if mode == "val" else "test_rows.parquet"))["row_id"]
        if row_ids is None:
            row_ids = ids
        if not ids.equals(row_ids):
            raise ValueError(f"{run}: row_id/order mismatch")
        values = np.load(directory / name, allow_pickle=False)
        if values.shape != (len(ids),) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError(f"{run}: invalid predictions")
        logits[run] = _logit(values)
    return family_blend(logits)


def fit_platt(scores: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    model = LogisticRegression(C=1e6, max_iter=1000)
    model.fit(scores.reshape(-1, 1), labels)
    return float(model.coef_[0, 0]), float(model.intercept_[0])


def _calibrate(scores: np.ndarray, slope: float, intercept: float) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-(slope * scores + intercept)))


def write_submission(template: Path, row_ids: Sequence[str], values: np.ndarray,
                     target: Path) -> None:
    """Fill ``click_probability`` for the template's rows, keeping its row order."""
    order = (pl.read_parquet(template, columns=["row_id"]) if template.suffix == ".parquet"
             else pl.read_csv(template).select("row_id")).with_row_index("__order")
    if order["row_id"].n_unique() != order.height or len(set(row_ids)) != len(row_ids):
        raise ValueError("Duplicate row_id in predictions or template")
    if len(values) != len(row_ids) or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Probabilities must be finite and in [0, 1]")
    table = pl.DataFrame({"row_id": row_ids, "click_probability": values})
    joined = order.join(table, on="row_id", how="left").sort("__order")
    if joined["click_probability"].null_count() or joined.height != len(row_ids):
        raise ValueError(f"{template.name}: rows do not match the predictions")
    joined.select("row_id", "click_probability").write_csv(target, float_precision=8)


def evaluate_calibration(meta, scores):
    """Temporal diagnostic for the calibrator only; base models already used val."""
    from sklearn.metrics import log_loss, brier_score_loss
    from ctr.features.assemble import purged_temporal_masks
    cut = int(meta["ts"].median())
    fit, valid = purged_temporal_masks(meta, cut)
    if not fit.any() or not valid.any():
        raise ValueError("Calibration diagnostic needs nonempty temporal halves")
    y = meta["clicked"].to_numpy().astype(np.float64)
    if len(np.unique(y[fit])) < 2 or len(np.unique(y[valid])) < 2:
        raise ValueError("Calibration diagnostic needs both classes in each half")
    slope, intercept = fit_platt(scores[fit], y[fit])
    results = {}
    for name, p in {"raw": _calibrate(scores[valid], 1, 0),
                    "platt": _calibrate(scores[valid], slope, intercept)}.items():
        results[name] = {"auc": auc(y[valid], p), "logloss": float(log_loss(y[valid], p)),
                         "brier": float(brier_score_loss(y[valid], p))}
    return {"cut": cut, "fit_rows": int(fit.sum()), "evaluation_rows": int(valid.sum()),
            "purged_fit_rows": int((meta["ts"].to_numpy() < cut).sum() - fit.sum()),
            "metrics": results, "platt": [slope, intercept],
            "scope": "calibrator holdout only; base models selected using full val"}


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
    if set(args.val_runs) != set(args.test_runs):
        raise ValueError("Use the same members/seeds for val and refitted test ensemble")
    from ctr.data.prepare import ensure_tables
    ensure_tables(paths)
    meta = pl.read_parquet(paths.cache_dir / "impressions.parquet",
                           columns=["row_id", "split", "clicked", "ts", "session_id"])
    val = meta.filter(pl.col("split") == "val")
    test = meta.filter(pl.col("split") == "test")
    y = val["clicked"].to_numpy().astype(np.int8)

    val_scores = blend_logits(paths, "val", args.val_runs, val["row_id"])
    diagnostic = evaluate_calibration(val, val_scores)
    slope, intercept = fit_platt(val_scores, y)
    val_prob = _calibrate(val_scores, slope, intercept)
    test_prob = _calibrate(blend_logits(paths, "test", args.test_runs, test["row_id"]), slope, intercept)

    args.out.mkdir(parents=True, exist_ok=True)
    val_template = args.data_dir / "val_predictions.csv"
    test_template = args.data_dir / "sample_submission.csv"
    write_submission(val_template if val_template.exists() else args.data_dir / "val.parquet", val["row_id"].to_list(), val_prob,
                     args.out / "val_predictions.csv")
    write_submission(test_template if test_template.exists() else args.data_dir / "test.parquet", test["row_id"].to_list(), test_prob,
                     args.out / "sample_submission.csv")
    report: Dict[str, object] = {
        "prediction_manifests": {
            "train": prediction_manifest(paths, "train", args.val_runs),
            "train_val": prediction_manifest(paths, "train_val", args.test_runs)},
        "calibration_evaluation": diagnostic,
        "full_val_calibration_is_in_sample": True,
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
