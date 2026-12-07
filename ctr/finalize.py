"""Refit selected runs on train+val with the number of rounds found on val.

A run is named ``<experiment>`` or ``<experiment>_seed<k>`` exactly as in
``work/runs/train``.  Boosting rounds are scaled by ``--gbdt-scale``; neural
steps by the row ratio, which keeps the number of passes over the data.

Run: ``python -m ctr.finalize --data-dir <raw> --runs g6_knn r_tabm_seed1``
"""

import argparse
import json
import logging
import re
from pathlib import Path
from typing import Optional, Tuple

import polars as pl

from ctr.config import PathsConfig, ModelConfig, ExperimentConfig
from ctr.train import run_experiment

__all__ = ["parse_run", "final_rounds"]

logger = logging.getLogger(__name__)


def parse_run(run: str) -> Tuple[str, Optional[int]]:
    match = re.fullmatch(r"(.+)_seed(\d+)", run)
    return (match.group(1), int(match.group(2))) if match else (run, None)


def final_rounds(paths: PathsConfig, run: str, gbdt_scale: float) -> int:
    result = json.loads((paths.run_dir / "train" / run / "result.json").read_text())
    if result["model"] == "neural":
        counts = pl.read_parquet(paths.cache_dir / "impressions.parquet", columns=["split"])
        n = dict(counts["split"].value_counts().iter_rows())
        scale = (n["train"] + n["val"]) / n["train"]
    elif result["model"] == "logreg":
        scale = 1.0
    else:
        scale = gbdt_scale
    return int(round(result["best_iteration"] * scale))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--runs", nargs="+", required=True)
    # Fixed refit heuristic. The rehearsal changes both volume and recency;
    # it does not identify a causal freshness effect or the optimal test rounds.
    parser.add_argument("--gbdt-scale", type=float, default=1.15)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = PathsConfig(data_dir=args.data_dir, work_dir=args.work_dir)
    from ctr.features.assemble import build_blocks, feature_signature
    for run in args.runs:
        experiment, seed = parse_run(run)
        result = json.loads((paths.run_dir / "train" / run / "result.json").read_text())
        if "model_config" not in result:
            raise ValueError(f"{run}: legacy run has no exact config/provenance; retrain first")
        build_blocks(paths, "train", result["blocks"])
        if feature_signature(paths, "train", result["blocks"], result.get("drop", [])) != result.get("feature_signature"):
            raise ValueError(f"{run}: selection run used different features; retrain first")
        rounds = final_rounds(paths, run, args.gbdt_scale)
        logger.info("final fit of %s with %d rounds", run, rounds)
        config = ExperimentConfig(experiment, ModelConfig(**result["model_config"]),
                                  tuple(result["blocks"]), result.get("note", ""),
                                  tuple(result.get("drop", [])))
        run_experiment(paths, config, "train_val", rounds=rounds, seed=seed)


if __name__ == "__main__":
    main()
