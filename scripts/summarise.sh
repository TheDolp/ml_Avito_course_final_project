#!/usr/bin/env bash
# Rebuild every comparison quoted in REPORT.md (paired bootstrap by device).
# Usage (on the server): scripts/summarise.sh [out.json]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${1:-work/runs/summary.json}"
X="x_xgb,x_xgb_seed1,x_xgb_seed2"
T="x_tabm,x_tabm_seed1,x_tabm_seed2"
D="x_dcn,x_dcn_seed1,x_dcn_seed2"
"${PY:-.venv/bin/python}" -m ctr.report --work-dir work --out "$OUT" \
  --blend "e_xgb=$X" "e_xgb_tabm=$X,$T" "e_three=$X,$T,$D" "e_four=$X,$T,$D,x_catboost" \
          "e_five=$X,$T,$D,x_catboost,h3_logreg_fe" \
          "s_three=x_xgb,x_tabm,x_dcn" "s_xgb_dcn=x_xgb,x_dcn" "s_xgb_tabm=x_xgb,x_tabm" \
  --compare \
  h2_logreg:h2b_logreg_transforms h2b_logreg_transforms:h3_logreg_fe \
  h2b_logreg_transforms:g4_history h3_logreg_fe:g6_knn h3_logreg_fe:g4_history \
  g1_context:g2_labels g2_labels:g3_exposure g3_exposure:g4_history \
  g4_history:g5_similarity g5_similarity:g6_knn g6_knn:g7_content g4_history:g6_knn \
  g6_knn:a_day_labels g6_knn:a_no_exposure g6_knn:c_catboost \
  g6_knn:r_simtier_xgb g6_knn:r_pastsim_xgb g6_knn:r_mlp g6_knn:r_tabm \
  r_dcn_noid:r_dcn r_dcn_noid:r_dcn_iddrop r_dcn_noid:r_final r_dcn_noid:r_din \
  r_dcn_noid:r_pairwise r_tabm:r_tabm_content \
  g4_history:x_xgb x_xgb:x_catboost x_xgb:x_tabm x_xgb:x_dcn \
  x_xgb:e_xgb e_xgb:e_xgb_tabm e_xgb_tabm:e_three e_three:e_four e_four:e_five e_three:e_five \
  x_xgb:e_four g4_history:e_four g4_history:e_three x_xgb:e_three \
  x_xgb:s_three e_three:s_three x_xgb:s_xgb_dcn s_xgb_dcn:s_three x_xgb:s_xgb_tabm \
  g4_history:s_xgb_dcn e_three:s_xgb_dcn
