"""Fast CPU checks of the logic that decides what goes into the submission.

Run: ``python -m tests.test_units`` (or pytest).  Checks that need torch are
skipped when it is not installed.
"""

import importlib.util
import json
import logging
import tempfile
import unittest
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import roc_auc_score

from ctr.config import PathsConfig
from ctr.evaluation import _SortedScores
from ctr.features.encodings import minutes_since_previous, past_counts, past_label_stats
from ctr.submit import family_blend, write_submission

logger = logging.getLogger(__name__)

_HAS_TORCH = importlib.util.find_spec("torch") is not None


def _random_log(n: int = 1500, seed: int = 0):
    rng = np.random.default_rng(seed)
    frame = pl.DataFrame({"k": rng.integers(0, 30, n).astype(str),
                          "j": rng.integers(0, 3, n).astype(str),
                          "ts": rng.integers(0, 600, n), "clicked": rng.integers(0, 2, n)})
    labelled = rng.random(n) < 0.7
    return frame, labelled


def test_past_features_match_brute_force() -> None:
    frame, labelled = _random_log()
    k, j = frame["k"].to_numpy(), frame["j"].to_numpy()
    ts, y = frame["ts"].to_numpy(), frame["clicked"].to_numpy()
    hours = ts // 60
    stats = past_label_stats(frame, ["k", "j"], labelled, hours)
    counts = past_counts(frame, ["k", "j"])
    gaps = minutes_since_previous(frame, ["k", "j"])
    for i in range(len(ts)):
        same = (k == k[i]) & (j == j[i])
        earlier_labels = same & (hours < hours[i]) & labelled
        assert stats[i, 0] == earlier_labels.sum() and stats[i, 1] == y[earlier_labels].sum()
        earlier = same & (ts < ts[i])
        assert counts[i] == earlier.sum()
        expected = ts[i] - ts[earlier].max() if earlier.any() else np.nan
        assert np.isclose(gaps[i], expected, equal_nan=True)


def test_fast_weighted_auc_matches_sklearn() -> None:
    rng = np.random.default_rng(1)
    y = (rng.random(5000) < 0.2).astype(np.int8)
    score = np.round(rng.random(5000) + 0.3 * y, 2)
    weights = rng.poisson(1.0, 5000).astype(float)
    assert abs(_SortedScores(y, score)(weights)
               - roc_auc_score(y, score, sample_weight=weights)) < 1e-12


def test_family_blend_gives_every_model_one_vote() -> None:
    logits = {"a": np.array([1.0]), "a_seed1": np.array([3.0]), "a_seed2": np.array([2.0]),
              "b": np.array([6.0])}
    assert np.isclose(family_blend(logits)[0], 4.0)


def test_submission_keeps_template_order_and_rejects_gaps() -> None:
    with tempfile.TemporaryDirectory() as folder:
        template = Path(folder) / "template.csv"
        pl.DataFrame({"row_id": ["c", "a", "b"], "click_probability": [0.5] * 3}).write_csv(template)
        target = Path(folder) / "out.csv"
        write_submission(template, ["a", "b", "c"], np.array([0.1, 0.2, 0.3]), target)
        written = pl.read_csv(target)
        assert written["row_id"].to_list() == ["c", "a", "b"]
        assert np.allclose(written["click_probability"].to_numpy(), [0.3, 0.1, 0.2])
        try:
            write_submission(template, ["a", "b", "d"], np.zeros(3), target)
        except ValueError:
            return
        raise AssertionError("a missing row_id must be rejected")


def test_final_rounds_scales_boosting_and_neural_runs() -> None:
    if not _HAS_TORCH:
        raise unittest.SkipTest("needs torch")
    from ctr.finalize import final_rounds, parse_run

    assert parse_run("x_xgb_seed2") == ("x_xgb", 2) and parse_run("x_xgb") == ("x_xgb", None)
    with tempfile.TemporaryDirectory() as folder:
        paths = PathsConfig(data_dir=Path(folder), work_dir=Path(folder))
        paths.cache_dir.mkdir(parents=True)
        pl.DataFrame({"split": ["train"] * 10 + ["val"] * 2}).write_parquet(
            paths.cache_dir / "impressions.parquet")
        for run, model in (("g", "xgboost"), ("n", "neural")):
            out = paths.run_dir / "train" / run
            out.mkdir(parents=True)
            (out / "result.json").write_text(json.dumps({"model": model, "best_iteration": 100}))
        assert final_rounds(paths, "g", 1.15) == 115
        assert final_rounds(paths, "n", 1.15) == 120


def test_neighbour_ties_are_ordered_by_position() -> None:
    if not _HAS_TORCH:
        raise unittest.SkipTest("needs torch")
    import torch

    from ctr.features.similarity import _deterministic_top

    scores = torch.tensor([[0.5] * 6 + [0.9, 0.1]])
    positions, values = _deterministic_top(scores, 4)
    assert positions.tolist() == [[6, 0, 1, 2]]
    assert torch.allclose(values, torch.tensor([[0.9, 0.5, 0.5, 0.5]]))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    for name, check in sorted(globals().items()):
        if name.startswith("test_") and callable(check):
            try:
                check()
            except unittest.SkipTest as reason:
                logger.info("skip %s (%s)", name, reason)
                continue
            logger.info("ok %s", name)


if __name__ == "__main__":
    main()
