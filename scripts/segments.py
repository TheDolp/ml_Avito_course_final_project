"""Segment AUC and calibration of the final candidates on val.

Probabilities are Platt-calibrated exactly like the submission, so the reliability
table shows what a user of the model would actually see.

Run on the server: ``python -m scripts.segments --runs g4_history s_xgb_dcn e_three``
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl

from ctr.config import PathsConfig
from ctr.evaluation import auc, segment_auc
from ctr.submit import fit_platt, evaluate_calibration
from ctr.features.assemble import purged_temporal_masks
from ctr.report import load_validation_prediction
from ctr.train import segment_masks

logger = logging.getLogger(__name__)


def _out_of_time(logit: np.ndarray, y: np.ndarray, early: np.ndarray, late: np.ndarray) -> list:
    """Platt fitted on the first half of val (by time), reliability on the second."""
    slope, intercept = fit_platt(logit[early], y[early])
    probability = 1.0 / (1.0 + np.exp(-(slope * logit[late] + intercept)))
    order = np.argsort(probability)
    return [{"predicted": float(probability[part].mean()),
             "observed": float(y[late][part].mean())} for part in np.array_split(order, 10)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("work/runs/segments.json"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    paths = PathsConfig(data_dir=Path("data"), work_dir=args.work_dir)
    meta = pl.read_parquet(paths.cache_dir / "impressions.parquet",
                           columns=["split", "clicked", "user_id", "item_id", "category",
                                    "history_count", "ts", "session_id"])
    valid = (meta["split"] == "val").to_numpy()
    fitted = (meta["split"] == "train").to_numpy()
    y = meta.filter(pl.col("split") == "val")["clicked"].to_numpy().astype(np.int8)
    masks = segment_masks(meta, valid, fitted)
    stamps = meta.filter(pl.col("split") == "val")["ts"].to_numpy()
    val_meta = meta.filter(pl.col("split") == "val")
    early, late_mask = purged_temporal_masks(val_meta, int(np.median(stamps)))
    report = {"sizes": {name: int(mask.sum()) for name, mask in masks.items()}, "runs": {}}
    for run in args.runs:
        prediction = load_validation_prediction(paths, run, "train")
        prediction = np.clip(prediction, 1e-6, 1 - 1e-6)
        logit = np.log(prediction / (1 - prediction))
        slope, intercept = fit_platt(logit, y)
        probability = 1.0 / (1.0 + np.exp(-(slope * logit + intercept)))
        order = np.argsort(probability)
        deciles = [{"predicted": float(probability[part].mean()), "observed": float(y[part].mean())}
                   for part in np.array_split(order, 10)]
        report["runs"][run] = {"val_auc": auc(y, prediction), "platt": [slope, intercept],
                               "segments": segment_auc(y, prediction, masks), "deciles": deciles,
                               "full_val_deciles_are_in_sample": True,
                               "calibration_evaluation": evaluate_calibration(val_meta, logit),
                               "out_of_time_deciles": _out_of_time(logit, y, early, late_mask)}
        logger.info("%s auc=%.5f %s", run, report["runs"][run]["val_auc"],
                    {k: round(v, 4) for k, v in report["runs"][run]["segments"].items()})
        late = report["runs"][run]["out_of_time_deciles"]
        logger.info("  out of time: top %.3f / %.3f, bottom %.3f / %.3f", late[-1]["predicted"],
                    late[-1]["observed"], late[0]["predicted"], late[0]["observed"])
        logger.info("  top decile predicted %.3f observed %.3f; bottom %.3f / %.3f",
                    deciles[-1]["predicted"], deciles[-1]["observed"], deciles[0]["predicted"],
                    deciles[0]["observed"])
    args.out.write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
