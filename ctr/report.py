"""Summarise finished runs: AUC table, segment AUC and paired bootstrap deltas.

Run: ``python -m ctr.report --compare g1_context:g2_labels g2_labels:g3_exposure``
"""

import argparse
import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import polars as pl

from ctr.config import PathsConfig
from ctr.evaluation import auc, paired_bootstrap
from ctr.submit import family_blend

__all__ = ["load_results", "compare_pairs", "blend_report", "validation_labels"]

logger = logging.getLogger(__name__)


def load_results(paths: PathsConfig, mode: str = "train") -> List[Dict]:
    results = []
    for path in sorted((paths.run_dir / mode).glob("*/result.json")):
        result = json.loads(path.read_text())
        result["run"] = path.parent.name
        results.append(result)
    return results


def validation_labels(paths: PathsConfig) -> Tuple[np.ndarray, np.ndarray]:
    """Labels and device ids of val rows, in the order predictions are stored."""
    meta = pl.read_parquet(paths.cache_dir / "impressions.parquet",
                           columns=["split", "clicked", "user_id"])
    part = meta.filter(pl.col("split") == "val")
    return part["clicked"].to_numpy().astype(np.int8), part["user_id"].to_numpy()



def load_validation_prediction(paths, run, mode="train"):
    ids = pl.read_parquet(paths.cache_dir / "impressions.parquet", columns=["split", "row_id"])
    expected = ids.filter(pl.col("split") == "val")["row_id"]
    directory = paths.run_dir / mode / run
    actual = pl.read_parquet(directory / "val_rows.parquet")["row_id"]
    values = np.load(directory / "val_pred.npy", allow_pickle=False)
    if not actual.equals(expected) or values.shape != (len(expected),):
        raise ValueError(f"{run}: validation row_id/order mismatch")
    if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError(f"{run}: invalid probabilities")
    return values


def compare_pairs(paths: PathsConfig, pairs: Sequence[Tuple[str, str]], mode: str = "train",
                  n_boot: int = 200) -> List[Dict]:
    y, users = validation_labels(paths)
    rows = []
    for baseline, candidate in pairs:
        missing = [r for r in (baseline, candidate)
                   if not (paths.run_dir / mode / r / "val_pred.npy").exists()]
        if missing:
            logger.warning("skipping %s -> %s: no predictions for %s", baseline, candidate,
                           ", ".join(missing))
            continue
        base = load_validation_prediction(paths, baseline, mode)
        new = load_validation_prediction(paths, candidate, mode)
        outcome = paired_bootstrap(y, base, new, users, n_boot=n_boot).as_dict()
        rows.append({"baseline": baseline, "candidate": candidate, **outcome})
    return rows


def blend_report(paths: PathsConfig, runs: Sequence[str], mode: str = "train") -> Dict:
    """Family-balanced logit blend of ``runs`` compared with the first of them."""
    y, users = validation_labels(paths)
    logits = {}
    for run in runs:
        p = np.clip(load_validation_prediction(paths, run, mode), 1e-6, 1 - 1e-6)
        logits[run] = np.log(p / (1 - p))
    blend = family_blend(logits)
    outcome = paired_bootstrap(y, logits[runs[0]], blend, users).as_dict()
    correlation = np.corrcoef(np.stack(list(logits.values())))
    return {"runs": list(runs), "blend_auc": auc(y, blend), "vs_first": outcome,
            "min_correlation": float(correlation.min())}


def _save_blend(paths: PathsConfig, spec: str, mode: str) -> Dict:
    """``name=a,b,c`` -> blend report; its predictions are stored as run ``name``."""
    name, runs = spec.split("=", 1)
    report = blend_report(paths, runs.split(","), mode)
    logits = {}
    for run in report["runs"]:
        p = np.clip(load_validation_prediction(paths, run, mode), 1e-6, 1 - 1e-6)
        logits[run] = np.log(p / (1 - p))
    folder = paths.run_dir / mode / name
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "val_pred.npy", 1.0 / (1.0 + np.exp(-family_blend(logits))))
    pl.read_parquet(paths.run_dir / mode / report["runs"][0] / "val_rows.parquet").write_parquet(folder / "val_rows.parquet")
    report["name"] = name
    return report


def _format_table(results: List[Dict], segments: Optional[Sequence[str]] = None) -> str:
    segments = list(segments or ("item_cold", "user_new", "user_seen", "history_present"))
    header = ["run", "val_auc", "iters", "feats", *segments]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for r in sorted(results, key=lambda item: item.get("val_auc") or 0.0):
        values = [r["run"], f"{r.get('val_auc', float('nan')):.5f}", str(r.get("best_iteration")),
                  str(r.get("n_features"))]
        values += [f"{r.get('segments', {}).get(s, float('nan')):.4f}" for s in segments]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--mode", default="train")
    parser.add_argument("--compare", nargs="*", default=[], help="baseline:candidate pairs")
    parser.add_argument("--blend", nargs="*", default=[],
                        help="name=run1,run2,... ; saved as run <name> so it can be compared")
    parser.add_argument("--out", type=Path, default=None, help="write a JSON summary here")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    paths = PathsConfig(data_dir=Path("."), work_dir=args.work_dir)
    results = load_results(paths, args.mode)
    logger.info(_format_table(results))
    blends = [_save_blend(paths, spec, args.mode) for spec in args.blend]
    for blend in blends:
        logger.info("blend %s (%d runs): auc=%.5f vs %s %+.5f [%+.5f, %+.5f], min corr %.3f",
                    blend["name"], len(blend["runs"]), blend["blend_auc"], blend["runs"][0],
                    blend["vs_first"]["delta"], blend["vs_first"]["ci_low"],
                    blend["vs_first"]["ci_high"], blend["min_correlation"])
    comparisons = compare_pairs(paths, [tuple(p.split(":")) for p in args.compare], args.mode)
    for row in comparisons:
        logger.info("%s -> %s: delta=%+.5f  95%% CI [%+.5f, %+.5f]", row["baseline"],
                    row["candidate"], row["delta"], row["ci_low"], row["ci_high"])
    if args.out:
        args.out.write_text(json.dumps({"results": results, "comparisons": comparisons,
                                        "blends": blends}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
