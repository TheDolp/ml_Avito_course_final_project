"""CPU scoring latency and size of a saved neural run (features already built).

Run: ``python -m ctr.benchmark --data-dir <raw> --run x_tabm``
"""

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Dict

import numpy as np
import torch

from ctr.config import PathsConfig
from ctr.data.tables import load_tables
from ctr.experiments import EXPERIMENTS
from ctr.features.assemble import MODES, load_matrix, row_mask
from ctr.models.base import ModelData
from ctr.models.neural.data import ItemStore
from ctr.models.neural.trainer import NeuralModel

__all__ = ["benchmark_run"]

logger = logging.getLogger(__name__)

_CANDIDATES = 20
_REPEATS = 100


def benchmark_run(paths: PathsConfig, run: str) -> Dict[str, object]:
    directory = paths.run_dir / "train" / run
    result = json.loads((directory / "result.json").read_text())
    saved = torch.load(directory / "model.pt", map_location="cpu", weights_only=False)
    model = NeuralModel(EXPERIMENTS[result["experiment"]].model)
    model.device = torch.device("cpu")
    model.params = saved["params"]
    model.preprocessor.__dict__.update(saved["preprocessor"])

    experiment = EXPERIMENTS[result["experiment"]]
    matrix = load_matrix(paths, "train", experiment.blocks, experiment.drop)
    rows = np.flatnonzero(row_mask(matrix.meta, MODES["train"].valid))[:2000]
    data = ModelData(X=matrix.X.iloc[rows].reset_index(drop=True), y=None,
                     categorical=matrix.categorical, rows=rows, tables=load_tables(paths))
    model.store = ItemStore.build(data, model.device)
    model.net = model._build()
    model.net.load_state_dict(saved["state_dict"])
    batch = model.preprocessor.transform(data, model.device)

    torch.set_num_threads(1)
    timings = []
    for repeat in range(_REPEATS):
        start = (repeat * _CANDIDATES) % (len(rows) - _CANDIDATES)
        index = torch.arange(start, start + _CANDIDATES)
        began = time.perf_counter()
        with torch.no_grad():
            model.net.eval()
            torch.sigmoid(model.net(
                type(batch)(**{k: getattr(batch, k)[index] for k in batch.__dataclass_fields__}),
                model.store)).mean(dim=1)
        timings.append((time.perf_counter() - began) * 1000.0)
    return {"run": run, "candidates": _CANDIDATES,
            "parameters": int(sum(p.numel() for p in model.net.parameters())),
            "p50_ms": float(np.percentile(timings, 50)),
            "p99_ms": float(np.percentile(timings, 99))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, default=Path("work"))
    parser.add_argument("--run", nargs="+", required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    paths = PathsConfig(data_dir=args.data_dir, work_dir=args.work_dir)
    args.out.mkdir(parents=True, exist_ok=True)
    for run in args.run:
        report = benchmark_run(paths, run)
        (args.out / f"latency_{run}.json").write_text(json.dumps(report, indent=2))
        logger.info("%s", report)


if __name__ == "__main__":
    main()
