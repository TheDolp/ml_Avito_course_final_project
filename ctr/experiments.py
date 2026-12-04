"""Registry of experiments, one entry per hypothesis."""

from typing import Dict, Tuple

from ctr.config import ExperimentConfig, ModelConfig

__all__ = ["EXPERIMENTS", "FULL_BLOCKS", "FINAL_BLOCKS", "register_experiment"]

EXPERIMENTS: Dict[str, ExperimentConfig] = {}

FULL_BLOCKS: Tuple[str, ...] = ("context", "labels", "exposure", "history", "similarity", "knn")

_XGB = ModelConfig(name="xgboost", num_rounds=6000)
_LGB = ModelConfig(name="lightgbm", num_rounds=6000)


def register_experiment(name: str, blocks: Tuple[str, ...], model: ModelConfig = _XGB,
                        note: str = "", drop: Tuple[str, ...] = ()) -> ExperimentConfig:
    if name in EXPERIMENTS:
        raise ValueError(f"experiment {name!r} is already registered")
    EXPERIMENTS[name] = ExperimentConfig(name=name, model=model, blocks=blocks, note=note,
                                         drop=drop)
    return EXPERIMENTS[name]


# --- stage 3: pre-MVP hypotheses ------------------------------------------------------
register_experiment("h0_category_rate", ("labels",),
                    ModelConfig("column", {"column": "cat_ctr"}), "category prior only")
register_experiment("h1_item_ctr", ("labels",),
                    ModelConfig("column", {"column": "item_ctr"}), "smoothed item CTR")
register_experiment(
    "h2_logreg", ("context", "labels", "exposure", "history"),
    ModelConfig("logreg", {"columns": (
        "item_ctr", "item_prior_ctr", "user_ctr", "user_n", "ui_clicks", "ui_shows_24h",
        "ui_minutes_since", "history_count", "hist_item_views", "hist_subcategory_share",
        "hist_price_gap_cat", "seller_reviews", "seller_is_pro", "item_share_24h")}),
    "linear model on the strongest signals")
register_experiment(
    "h2b_logreg_transforms", ("context", "labels", "exposure", "history"),
    ModelConfig("logreg", {
        "logit": ("item_ctr", "item_prior_ctr", "user_ctr"),
        "log1p": ("user_n", "ui_shows_24h", "history_count", "seller_reviews",
                  "hist_item_views"),
        "columns": ("ui_clicks", "hist_subcategory_share", "hist_price_gap_cat",
                    "seller_is_pro", "item_share_24h"),
        "bins": {"ui_minutes_since": (3, 6, 31)},
    }), "h2 features with logits, log counts and recency bins; no new inputs")
register_experiment(
    "h3_logreg_fe", FULL_BLOCKS,
    ModelConfig("logreg", {
        "logit": ("item_ctr", "item_prior_ctr", "user_ctr", "user_cat_ctr", "cat_ctr",
                  "cond_ctr", "reviews_ctr", "knn_text50_ctr"),
        "log1p": ("user_n", "ui_shows_24h", "history_count", "seller_reviews",
                  "hist_item_views"),
        "columns": ("item_n", "ui_clicks", "user_clicks", "seller_is_pro", "item_share_24h",
                    "item_shows_24h", "hist_subcategory_share", "hist_price_gap_cat",
                    "image_sim_max", "price_gap_subcat"),
        "bins": {"ui_minutes_since": (3, 6, 31), "u_minutes_since": (3, 31, 121),
                 "hist_item_rank": (1, 4)},
        "onehot": ("category", "condition", "listing_kind"),
    }), "linear model with CTR transforms and recency bins")
register_experiment("g1_context", ("context",), note="listing attributes only")
register_experiment("g2_labels", ("context", "labels"), note="+ past click rates")
register_experiment("g3_exposure", ("context", "labels", "exposure"), note="+ exposure history")
register_experiment("g4_history", ("context", "labels", "exposure", "history"),
                    note="+ view-history match")
register_experiment("g5_similarity", ("context", "labels", "exposure", "history", "similarity"),
                    note="+ embedding similarity to history")
register_experiment("g6_knn", FULL_BLOCKS, note="+ neighbour click rate")
register_experiment("g7_content", (*FULL_BLOCKS, "content"), note="+ PCA of item embeddings")

# --- ablations around leakage-sensitive choices ---------------------------------------
register_experiment("a_day_labels",
                    ("context", "labels_day", "exposure", "history", "similarity", "knn"),
                    note="label statistics from completed periods only")
register_experiment("a_no_exposure", ("context", "labels", "history", "similarity", "knn"),
                    note="full set without exposure features")
register_experiment("c_catboost", FULL_BLOCKS, ModelConfig("catboost", num_rounds=8000),
                    "CatBoost on the full set")
register_experiment("c_lightgbm", FULL_BLOCKS, _LGB, "LightGBM on the full set")

# --- stage 7: tuned members of the final blend ------------------------------------------
FINAL_BLOCKS: Tuple[str, ...] = (*FULL_BLOCKS, "past_sim")
# Found by ``ctr.tune`` (40 trials) on the last hours of train, not on val.
_TUNED_XGB = ModelConfig("xgboost", {
    "learning_rate": 0.032, "max_depth": 6, "min_child_weight": 176.0, "subsample": 0.88,
    "colsample_bytree": 0.72, "reg_lambda": 43.0, "reg_alpha": 0.0016, "max_cat_threshold": 119,
}, num_rounds=6000)


# --- stage 5: ideas from the literature review ------------------------------------------
def _neural(**params: object) -> ModelConfig:
    return ModelConfig("neural", params)


register_experiment("r_simtier_xgb", (*FULL_BLOCKS, "simtier"),
                    note="XGBoost + similarity-tier histograms (SimTier)")
register_experiment("r_pastsim_xgb", (*FULL_BLOCKS, "past_sim"),
                    note="XGBoost + similarity to listings shown/clicked earlier")
register_experiment("r_mlp", FULL_BLOCKS,
                    _neural(arch="mlp", use_id=False, use_content=False),
                    "MLP with piecewise-linear numeric embeddings on the engineered features")
register_experiment("a_mlp_no_ema", FULL_BLOCKS,
                    _neural(arch="mlp", use_id=False, use_content=False, ema_halflife=0.0,
                            cosine=False),
                    "r_mlp without weight averaging and cosine decay: how noisy the curve gets")
register_experiment("r_dcn_noid", FULL_BLOCKS, _neural(arch="dcn", use_id=False),
                    "DCN-v2 + content projection, no item id")
register_experiment("r_dcn", FULL_BLOCKS, _neural(arch="dcn"),
                    "DCN-v2 + item id + content projection")
register_experiment("r_final", FULL_BLOCKS, _neural(arch="final", use_id=False),
                    "FinalMLP-style two gated streams with bilinear fusion")
register_experiment("r_tabm", FULL_BLOCKS,
                    _neural(arch="tabm", members=32, hidden=(384, 384, 384), batch_size=1024,
                            dropout=0.1, lr=2e-3, weight_decay=3e-4, embedding_decay=0.0,
                            grad_clip=1.0, bins=16, min_count=10, use_id=False,
                            use_content=False, epochs=6),
                    "TabM: efficient ensemble of MLPs with piecewise-linear embeddings")
register_experiment("r_tabm_content", FULL_BLOCKS,
                    _neural(arch="tabm", members=32, hidden=(384, 384, 384), batch_size=1024,
                            dropout=0.1, lr=2e-3, weight_decay=3e-4, embedding_decay=0.0,
                            grad_clip=1.0, bins=16, min_count=10, use_id=False,
                            use_content=True, epochs=6),
                    "TabM + projected text and image vectors")
register_experiment("r_din", FULL_BLOCKS, _neural(arch="dcn", use_history=True, use_id=False),
                    "DCN-v2 + DIN target attention over the view history")
register_experiment("r_dcn_iddrop", FULL_BLOCKS, _neural(arch="dcn", id_dropout=0.2),
                    "DCN-v2 with item-id dropout")
register_experiment("r_pairwise", FULL_BLOCKS,
                    _neural(arch="dcn", pairwise=0.3, use_id=False),
                    "DCN-v2 with 0.7 BCE + 0.3 pairwise ranking loss")


register_experiment("x_xgb", FINAL_BLOCKS, _TUNED_XGB, "tuned XGBoost + past similarity")
register_experiment("x_catboost", FINAL_BLOCKS, ModelConfig("catboost", num_rounds=8000),
                    "CatBoost + past similarity")
register_experiment("x_tabm", FINAL_BLOCKS, EXPERIMENTS["r_tabm"].model,
                    "TabM + past similarity")
register_experiment("x_dcn", FINAL_BLOCKS, EXPERIMENTS["r_dcn_noid"].model,
                    "DCN-v2 without item id + past similarity")
