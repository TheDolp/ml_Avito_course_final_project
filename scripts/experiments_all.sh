#!/usr/bin/env bash
# The experiment lists of the report, in stage order (used by reproduce.sh).
# shellcheck disable=SC2034
PRE_MVP="h0_category_rate h1_item_ctr h2_logreg h2b_logreg_transforms h3_logreg_fe g1_context g2_labels \
g3_exposure g4_history g5_similarity g6_knn g7_content"
ABLATIONS="a_day_labels a_no_exposure c_catboost a_mlp_no_ema"
RND_FEATURES="r_simtier_xgb r_pastsim_xgb"
RND_NEURAL="r_mlp r_dcn r_dcn_noid r_dcn_iddrop r_final r_tabm r_tabm_content r_din r_pairwise"
# Stage 7: compared with the blend but not part of it.
EXTRA_FINAL="x_catboost"
# Fit on day 0 only, to measure how much one more day of data is worth.
REHEARSAL="x_xgb x_tabm x_dcn"
