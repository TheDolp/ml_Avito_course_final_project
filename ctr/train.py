"""Run one registered experiment and store predictions and metrics.

``--mode train`` fits on train and early-stops on val; ``--mode tune`` does the
same on the last hours of train; ``--mode train_val`` refits on train+val with a
fixed number of rounds (``--rounds``) and only produces test predictions.

Run: ``python -m ctr.train --data-dir <raw> --exp g6_knn``
"""

import argparse
import dataclasses
import json
import logging
import random
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import polars as pl

from ctr.config import ExperimentConfig, PathsConfig
from ctr.data.tables import Tables, load_tables
from ctr.evaluation import auc, segment_auc
from ctr.experiments import EXPERIMENTS
from ctr.features.assemble import MODES, Matrix, load_matrix, row_mask, mode_masks, feature_signature
from ctr.models import build_model
from ctr.models.base import ModelData
from ctr.provenance import runtime_versions, digest_file, digest_json

__all__ = ["run_experiment", "segment_masks", "set_seed"]

logger = logging.getLogger(__name__)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        logger.warning("torch is not installed; only numpy is seeded")


def _subset(matrix: Matrix, mask: np.ndarray, labels: np.ndarray, tables: Optional[Tables],
            with_labels: bool = True) -> ModelData:
    return ModelData(X=matrix.X.loc[mask].reset_index(drop=True),
                     y=labels[mask] if with_labels else None,
                     categorical=matrix.categorical, rows=np.flatnonzero(mask), tables=tables)


def segment_masks(meta: pl.DataFrame, scored: np.ndarray, fitted: np.ndarray) -> Dict[str, np.ndarray]:
    """Boolean masks (within the scored rows) for the segments reported next to AUC."""
    part = meta.filter(pl.Series(scored))
    train = meta.filter(pl.Series(fitted))
    seen_item = part["item_id"].is_in(train["item_id"].unique().implode()).to_numpy()
    seen_user = part["user_id"].is_in(train["user_id"].unique().implode()).to_numpy()
    masks = {f"cat_{c}": (part["category"] == c).to_numpy()
             for c in ("bags", "chairs", "lighting", "sneakers")}
    masks.update({"item_cold": ~seen_item, "item_warm": seen_item,
                  "user_new": ~seen_user, "user_seen": seen_user,
                  "history_empty": (part["history_count"] == 0).to_numpy(),
                  "history_present": (part["history_count"] > 0).to_numpy()})
    return masks


def run_experiment(paths: PathsConfig, config: ExperimentConfig, mode: str,
                   rounds: Optional[int] = None, seed: Optional[int] = None) -> Dict[str, object]:
    started = time.time()
    if MODES[mode].valid is None and rounds is None:
        raise ValueError(f"mode {mode!r} has no validation set: pass --rounds or use ctr.finalize")
    changes = {}
    if rounds is not None:
        changes["num_rounds"] = rounds
    if seed is not None:
        changes["seed"] = seed
    model_cfg = dataclasses.replace(config.model, **changes)
    set_seed(model_cfg.seed)
    matrix = load_matrix(paths, mode, config.blocks, config.drop)
    labels = matrix.meta["clicked"].fill_null(0).to_numpy().astype(np.float32)
    _, fit_mask, valid_mask = mode_masks(matrix.meta, mode)
    test_mask = row_mask(matrix.meta, pl.col("split") == "test")

    model = build_model(model_cfg.name, model_cfg)
    tables = load_tables(paths) if model.needs_tables else None
    valid_data = None if valid_mask is None else _subset(matrix, valid_mask, labels, tables)
    model.fit(_subset(matrix, fit_mask, labels, tables), valid_data)

    suffix = "" if seed is None else f"_seed{seed}"
    out = paths.run_dir / mode / f"{config.name}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    result: Dict[str, object] = {
        "experiment": config.name, "mode": mode, "model": model_cfg.name,
        "params": {k: (list(v) if isinstance(v, tuple) else v)
                   for k, v in dict(model_cfg.params).items()},
        "blocks": list(config.blocks), "n_features": matrix.X.shape[1],
        "runtime": runtime_versions(),
        "training_code_sha256": digest_json({
            str(p.relative_to(Path(__file__).parent)): digest_file(p)
            for p in [Path(__file__), *sorted((Path(__file__).parent / "models").rglob("*.py"))]}),
        "feature_signature": feature_signature(paths, mode, config.blocks, config.drop),
        "drop": list(config.drop),
        "model_config": dataclasses.asdict(model_cfg),
        "fit_rows": int(fit_mask.sum()),
        "valid_rows": 0 if valid_mask is None else int(valid_mask.sum()),
        "effective_params": getattr(model, "params", dict(model_cfg.params)),
        "best_iteration": model.best_iteration, "seed": model_cfg.seed, "note": config.note,
    }
    np.save(out / "test_pred.npy",
            model.predict(_subset(matrix, test_mask, labels, tables, with_labels=False)))
    if valid_data is not None:
        prediction = model.predict(valid_data)
        np.save(out / "val_pred.npy", prediction)
        y_valid = valid_data.y.astype(np.int8)
        result["val_auc"] = auc(y_valid, prediction)
        result["segments"] = segment_auc(y_valid, prediction,
                                         segment_masks(matrix.meta, valid_mask, fit_mask))
    model.save(out)
    matrix.meta.filter(pl.Series(test_mask)).select("row_id").write_parquet(out / "test_rows.parquet")
    if valid_mask is not None:
        matrix.meta.filter(pl.Series(valid_mask)).select("row_id").write_parquet(out / "val_rows.parquet")
    importance = model.feature_importance()
    if importance:
        (out / "importance.json").write_text(json.dumps(importance, indent=1))
    result["minutes"] = round((time.time() - started) / 60.0, 2)
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False,
                                                default=str))
    logger.info("%s [%s]: val_auc=%s features=%d %.1f min", config.name, mode,
                result.get("val_auc"), matrix.X.shape[1], result["minutes"])
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--exp", nargs="+", required=True)
    parser.add_argument("--mode", choices=sorted(MODES), default="train")
    parser.add_argument("--rounds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", choices=["cpu", "cuda", "mps"], help="Explicit training device; MPS is supported for neural models")
    parser.add_argument("--params-json", type=Path, help="Exact params or Optuna best JSON; overrides registry params")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = PathsConfig(data_dir=args.data_dir, work_dir=args.work_dir)
    for name in args.exp:
        config = EXPERIMENTS[name]
        if args.params_json:
            selected = json.loads(args.params_json.read_text())
            params = {**dict(config.model.params), **selected.get("params", selected)}
            config = dataclasses.replace(config, model=dataclasses.replace(config.model, params=params))
        if args.device:
            if args.device == "mps" and config.model.name != "neural":
                raise ValueError("MPS is only supported for neural models")
            config = dataclasses.replace(config, model=dataclasses.replace(
                config.model, params={**dict(config.model.params), "device": args.device}))
        run_experiment(paths, config, args.mode, args.rounds, args.seed)


if __name__ == "__main__":
    main()
