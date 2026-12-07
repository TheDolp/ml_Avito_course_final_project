"""Load the compact tables and align items, embeddings and histories by index."""

import logging
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import polars as pl

from ctr.config import PathsConfig

__all__ = ["MAX_HISTORY", "Tables", "load_tables"]

logger = logging.getLogger(__name__)

MAX_HISTORY = 30


@dataclass(frozen=True)
class Tables:
    """All inputs in memory.

    ``item_index`` is the position of an item in ``items`` and in the embedding
    matrices.  ``history_items[u]`` lists item indices of device ``u`` ordered
    from the most recent view, padded with -1.
    """

    impressions: pl.DataFrame
    items: pl.DataFrame
    history: pl.DataFrame
    text: np.ndarray
    image: np.ndarray

    @cached_property
    def row_item_index(self) -> np.ndarray:
        return self._item_codes(self.impressions)

    @cached_property
    def history_users(self) -> pl.DataFrame:
        users = self.history.select("user_id").unique().sort("user_id")
        return users.with_row_index("user_index")

    @cached_property
    def row_history_index(self) -> np.ndarray:
        """Row -> position in ``history_items`` (-1 for devices without history)."""
        joined = (self.impressions.select("user_id").with_row_index("__row")
                  .join(self.history_users, on="user_id", how="left").sort("__row"))
        return joined["user_index"].cast(pl.Int64).fill_null(-1).to_numpy()

    @cached_property
    def history_items(self) -> np.ndarray:
        return self._pad(self._item_codes(self.history), np.int64, -1)

    @cached_property
    def history_hours(self) -> np.ndarray:
        return self._pad(self.history["hours_before_training"].to_numpy(), np.float32, 0.0)

    def _item_codes(self, frame: pl.DataFrame) -> np.ndarray:
        lookup = self.items.select("item_id").with_row_index("item_index")
        joined = (frame.select("item_id").with_row_index("__row")
                  .join(lookup, on="item_id", how="left").sort("__row"))
        return joined["item_index"].cast(pl.Int64).to_numpy()

    def _pad(self, values: np.ndarray, dtype: type, fill: float) -> np.ndarray:
        users = (self.history.select("user_id")
                 .join(self.history_users, on="user_id", how="left", maintain_order="left"))
        user_index = users["user_index"].cast(pl.Int64).to_numpy()
        position = self.history["recency_rank"].to_numpy() - 1
        padded = np.full((self.history_users.height, MAX_HISTORY), fill, dtype=dtype)
        padded[user_index, position] = values
        return padded


def load_tables(paths: PathsConfig) -> Tables:
    """Read cached tables and embeddings, with items in embedding order."""
    import pyarrow.parquet as pq
    from ctr.data.prepare import ensure_tables

    ensure_tables(paths)

    impressions = pl.read_parquet(paths.cache_dir / "impressions.parquet")
    history = (pl.read_parquet(paths.cache_dir / "history.parquet")
               .sort(["user_id", "recency_rank"]))
    items = pl.read_parquet(paths.cache_dir / "items.parquet")

    embeddings = pq.read_table(paths.data_dir / "item_embeddings.parquet")
    ids = pl.Series("item_id", embeddings.column("item_id").to_pylist())
    order = pl.DataFrame(ids).with_row_index("__row")
    items = order.join(items, on="item_id", how="left", maintain_order="left").drop("__row")
    if items["price"].null_count():
        raise ValueError("embedding table has items that never appear in the data")

    text = _flatten_embeddings(embeddings.column("text_embedding"), 384)
    image = _flatten_embeddings(embeddings.column("image_embedding"), 512)
    logger.info("tables: rows=%d items=%d history=%d", impressions.height, items.height,
                history.height)
    return Tables(impressions=impressions, items=items, history=history,
                  text=text, image=image)


def _flatten_embeddings(column, width: int) -> np.ndarray:
    chunks = [chunk.flatten().to_numpy(zero_copy_only=False) for chunk in column.chunks]
    return np.concatenate(chunks).astype(np.float32).reshape(-1, width)
