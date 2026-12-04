"""Frozen configuration objects shared by data preparation, features and training."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Tuple

__all__ = [
    "SPLITS",
    "TARGET",
    "ITEM_ATTRIBUTES",
    "CATEGORICAL_ATTRIBUTES",
    "PathsConfig",
    "ModelConfig",
    "ExperimentConfig",
]

SPLITS: Tuple[str, ...] = ("train", "val", "test")
TARGET: str = "clicked"

CATEGORICAL_ATTRIBUTES: Tuple[str, ...] = (
    "category", "subcategory", "product_kind", "clothing_kind", "listing_kind",
    "sale_kind", "condition_clothing", "condition_furniture", "color",
    "availability", "shoe_size", "size", "brand", "audience", "shoe_kind_women",
    "shoe_kind_men", "bag_kind", "material", "product_type", "materials",
    "lighting_kind", "season", "condition",
)

ITEM_ATTRIBUTES: Tuple[str, ...] = (
    "price", "image_count", "delivery_available", "seller_rating",
    "seller_reviews", "seller_is_pro", "has_image", *CATEGORICAL_ATTRIBUTES,
)


@dataclass(frozen=True)
class PathsConfig:
    """Where raw inputs live and where derived artefacts are written."""

    data_dir: Path
    work_dir: Path = field(default_factory=lambda: Path("work"))

    @property
    def cache_dir(self) -> Path:
        return self.work_dir / "cache"

    @property
    def feature_dir(self) -> Path:
        return self.work_dir / "features"

    @property
    def run_dir(self) -> Path:
        return self.work_dir / "runs"


@dataclass(frozen=True)
class ModelConfig:
    """Which registered model to build and its hyper-parameters."""

    name: str
    params: Mapping[str, Any] = field(default_factory=dict)
    num_rounds: int = 3000
    early_stopping: int = 150
    seed: int = 42


@dataclass(frozen=True)
class ExperimentConfig:
    """One reproducible experiment: a model on a list of feature blocks."""

    name: str
    model: ModelConfig
    blocks: Tuple[str, ...]
    note: str = ""
    drop: Tuple[str, ...] = ()
