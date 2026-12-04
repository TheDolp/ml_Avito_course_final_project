"""DIAGNOSTIC ONLY: how much val AUC the look-ahead leak would "buy".

Adds features that read *future* rows (time to the next show of the same item,
number of later rows of the session) to the full feature set and trains XGBoost.
Its predictions are never saved for submission; the number only shows what is
deliberately left out.  Lives outside the ``ctr`` package so that no experiment
can pick these columns up by accident.

Run on the server from the project root: ``python -m scripts.leak_upper_bound``
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np
import polars as pl

from ctr.config import PathsConfig
from ctr.evaluation import auc
from ctr.experiments import EXPERIMENTS, FULL_BLOCKS
from ctr.features.assemble import MODES, load_matrix, row_mask
from ctr.models import build_model
from ctr.models.base import ModelData

logger = logging.getLogger(__name__)


def _future_columns(meta: pl.DataFrame) -> dict:
    frame = meta.select("user_id", "item_id", "session_id", "ts").with_row_index("row")
    stamps = (frame.select("user_id", "item_id", "ts").unique()
              .sort(["user_id", "item_id", "ts"])
              .with_columns(pl.col("ts").shift(-1).over(["user_id", "item_id"]).alias("next")))
    joined = frame.join(stamps, on=["user_id", "item_id", "ts"], how="left").sort("row")
    later = joined.select(pl.len().over("session_id") - pl.col("ts").rank("max").over("session_id"))
    return {"FUTURE_minutes_to_reshow": (joined["next"] - joined["ts"]).cast(pl.Float32)
            .fill_null(float("nan")).to_numpy(),
            "FUTURE_session_rows_after": later.to_series().cast(pl.Float32).to_numpy()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = PathsConfig(data_dir=args.data_dir, work_dir=args.work_dir)
    matrix = load_matrix(paths, "train", FULL_BLOCKS)
    columns = _future_columns(matrix.meta)
    features = matrix.X.assign(**columns)
    fit = row_mask(matrix.meta, MODES["train"].fit)
    valid = row_mask(matrix.meta, MODES["train"].valid)
    labels = matrix.meta["clicked"].fill_null(0).to_numpy().astype(np.float32)
    config = EXPERIMENTS["g6_knn"].model
    model = build_model(config.name, config)

    def subset(mask: np.ndarray) -> ModelData:
        return ModelData(X=features.loc[mask].reset_index(drop=True), y=labels[mask],
                         categorical=matrix.categorical, rows=np.flatnonzero(mask))

    model.fit(subset(fit), subset(valid))
    score = auc(labels[valid].astype(np.int8), model.predict(subset(valid)))
    result = {"leaky_upper_bound_val_auc": score, "future_columns": sorted(columns),
              "note": "diagnostic only, never used for predictions"}
    paths.run_dir.mkdir(parents=True, exist_ok=True)
    (paths.run_dir / "leak_upper_bound.json").write_text(json.dumps(result, indent=2))
    logger.info("LEAKY upper bound (not a model to use): val_auc=%.5f", score)


if __name__ == "__main__":
    main()
