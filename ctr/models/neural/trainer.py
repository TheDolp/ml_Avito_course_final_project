"""Training loop for the neural models (everything lives on one GPU)."""

import copy
import logging
import math
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Callable, Dict, Optional

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

from ctr.config import ModelConfig
from ctr.models.base import BaseModel, ModelData, register_model
from ctr.models.neural.averaging import WeightAverage
from ctr.models.neural.data import Batch, ItemStore, Preprocessor
from ctr.models.neural.nets import CTRNet, NetConfig

__all__ = ["NeuralModel", "DEFAULTS"]

logger = logging.getLogger(__name__)

DEFAULTS: Dict[str, Any] = {
    "arch": "dcn", "batch_size": 4096, "lr": 1e-3, "weight_decay": 1e-5,
    "embedding_decay": 1e-4, "epochs": 5, "evals_per_epoch": 4, "patience": 8,
    "bins": 32, "min_count": 20, "id_min_count": 5, "emb_dim": 8, "ple_width": 8,
    "content_dim": 32, "hidden": (400, 400, 200), "dropout": 0.2, "cross_layers": 3,
    "cross_rank": 64, "members": 32, "use_id": True, "use_content": True,
    "use_history": False, "pairwise": 0.0, "id_dropout": 0.0, "grad_clip": 5.0,
    "cosine": True, "ema_halflife": 0.25,
}


def _take(batch: Batch, index: torch.Tensor) -> Batch:
    return Batch(**{name: getattr(batch, name)[index] for name in Batch.__dataclass_fields__})


def _pairwise_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Logistic loss on (clicked, not clicked) pairs inside the batch."""
    positive = logits[labels > 0.5]
    negative = logits[labels < 0.5]
    if positive.numel() == 0 or negative.numel() == 0:
        return logits.sum() * 0.0
    chosen = negative[torch.randint(0, negative.shape[0], (positive.shape[0],),
                                    device=logits.device)]
    return nn.functional.softplus(chosen - positive).mean()


def _lr_curve(warmup: int, horizon: int, cosine: bool) -> Callable[[int], float]:
    def factor(step: int) -> float:
        ramp = min(1.0, (step + 1) / warmup)
        if not cosine:
            return ramp
        return ramp * 0.5 * (1.0 + math.cos(math.pi * min(step, horizon) / horizon))

    return factor


@register_model("neural")
class NeuralModel(BaseModel):
    needs_tables = True

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__(cfg)
        self.params = {**DEFAULTS, **dict(cfg.params)}
        self.device = torch.device(self.params.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
        self.preprocessor = Preprocessor(self.params["bins"], self.params["min_count"],
                                         self.params["id_min_count"])
        self.store: Optional[ItemStore] = None
        self.net: Optional[CTRNet] = None
        self.history: list = []

    def _build(self) -> CTRNet:
        p = self.params
        config = NetConfig(
            arch=p["arch"], edges=self.preprocessor.edges,
            n_missing=len(self.preprocessor.missing_columns),
            cardinalities=tuple(self.preprocessor.cardinalities()),
            n_items=self.preprocessor.item_vocabulary.size + 1, emb_dim=p["emb_dim"],
            ple_width=p["ple_width"], content_dim=p["content_dim"], hidden=tuple(p["hidden"]),
            dropout=p["dropout"], cross_layers=p["cross_layers"], cross_rank=p["cross_rank"],
            members=p["members"], use_id=p["use_id"], use_content=p["use_content"],
            use_history=p["use_history"], id_dropout=p["id_dropout"])
        return CTRNet(config).to(self.device)

    def _optimizer(self) -> torch.optim.Optimizer:
        """Separate decay for id/categorical embeddings; none on biases and norms."""
        groups = {"embedding": [], "plain": [], "none": []}
        for name, parameter in self.net.named_parameters():
            if ".categorical." in name or ".item." in name or ".recency." in name:
                groups["embedding"].append(parameter)
            elif parameter.ndim < 2 or name.endswith("bias"):
                groups["none"].append(parameter)
            else:
                groups["plain"].append(parameter)
        decay = {"embedding": self.params["embedding_decay"], "plain": self.params["weight_decay"],
                 "none": 0.0}
        return torch.optim.AdamW([{"params": groups[k], "weight_decay": decay[k]}
                                  for k in groups if groups[k]], lr=self.params["lr"])

    def fit(self, train: ModelData, valid: Optional[ModelData]) -> None:
        torch.manual_seed(self.cfg.seed)
        self.preprocessor.fit(train)
        self.store = ItemStore.build(train, self.device)
        train_batch = self.preprocessor.transform(train, self.device)
        valid_batch = None if valid is None else self.preprocessor.transform(valid, self.device)
        self.net = self._build()
        optimizer = self._optimizer()

        batch_size = self.params["batch_size"]
        steps_per_epoch = len(train.y) // batch_size
        planned = self.params["epochs"] * steps_per_epoch
        # A refit without validation stops at num_rounds on the same learning-rate curve.
        total = planned if valid is not None else self.cfg.num_rounds
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, _lr_curve(max(1, steps_per_epoch // 4), max(planned, total),
                                 self.params["cosine"]))
        average = None
        if self.params["ema_halflife"] > 0:
            halflife = self.params["ema_halflife"] * steps_per_epoch
            average = WeightAverage(self.net, 0.5 ** (1.0 / halflife))
        every = max(1, steps_per_epoch // self.params["evals_per_epoch"])
        best_auc, best_state, since_best, step = -1.0, None, 0, 0
        generator = torch.Generator().manual_seed(self.cfg.seed)
        started = time.time()
        while step < total:
            order = torch.randperm(len(train.y), generator=generator).to(self.device)
            for start in range(0, steps_per_epoch * batch_size, batch_size):
                batch = _take(train_batch, order[start:start + batch_size])
                self.net.train()
                logits = self.net(batch, self.store)
                labels = batch.label[:, None].expand_as(logits)
                loss = nn.functional.binary_cross_entropy_with_logits(logits, labels)
                if self.params["pairwise"] > 0:
                    weight = self.params["pairwise"]
                    loss = (1 - weight) * loss + weight * _pairwise_loss(logits.mean(1), batch.label)
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.params["grad_clip"])
                optimizer.step()
                schedule.step()
                if average is not None:
                    average.update()
                step += 1
                if valid_batch is not None and (step % every == 0 or step == total):
                    with average.applied() if average else nullcontext():
                        score = roc_auc_score(valid.y, self._predict_batch(valid_batch))
                        state = copy.deepcopy(self.net.state_dict()) if score > best_auc else None
                    self.history.append((step, float(score)))
                    logger.info("step %d (epoch %.2f) loss %.4f val_auc %.5f %.0fs", step,
                                step / steps_per_epoch, loss.item(), score, time.time() - started)
                    if state is not None:
                        best_auc, best_state, since_best = score, state, 0
                        self.best_iteration = step
                    else:
                        since_best += 1
                if step >= total or since_best >= self.params["patience"]:
                    break
            if since_best >= self.params["patience"]:
                break
        if best_state is not None:
            self.net.load_state_dict(best_state)
        else:
            self.best_iteration = step
            if average is not None:
                average.commit()
        logger.info("neural best step %s of %d steps/epoch", self.best_iteration, steps_per_epoch)

    @torch.no_grad()
    def _predict_batch(self, batch: Batch, size: int = 8192) -> np.ndarray:
        self.net.eval()
        n = batch.label.shape[0]
        out = []
        for start in range(0, n, size):
            index = torch.arange(start, min(start + size, n), device=self.device)
            out.append(torch.sigmoid(self.net(_take(batch, index), self.store)).mean(dim=1).cpu())
        return torch.cat(out).numpy()

    def predict(self, data: ModelData) -> np.ndarray:
        return self._predict_batch(self.preprocessor.transform(data, self.device))

    def save(self, directory: Path) -> None:
        torch.save({"state_dict": self.net.state_dict(), "params": self.params,
                    "preprocessor": self.preprocessor.__dict__,
                    "history": self.history}, directory / "model.pt")
