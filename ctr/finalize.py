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

from ctr.config import PathsConfig
from ctr.experiments import EXPERIMENTS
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
    # Rounds grew almost in proportion to rows in the day0 rehearsal (593 -> 1023 for
    # twice the rows); train+val has 1.19 times the rows of train.
    parser.add_argument("--gbdt-scale", type=float, default=1.15)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = PathsConfig(data_dir=args.data_dir, work_dir=args.work_dir)
    for run in args.runs:
        experiment, seed = parse_run(run)
        rounds = final_rounds(paths, run, args.gbdt_scale)
        logger.info("final fit of %s with %d rounds", run, rounds)
        run_experiment(paths, EXPERIMENTS[experiment], "train_val", rounds=rounds, seed=seed)


if __name__ == "__main__":
    main()
