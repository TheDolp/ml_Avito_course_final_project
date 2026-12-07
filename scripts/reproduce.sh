#!/usr/bin/env bash
# End-to-end reproduction on a GPU machine: tables -> features -> experiments ->
# final refit -> submission files -> diagnostics -> results/.
# Usage: bash scripts/reproduce.sh <raw-data-dir> [python]
set -euo pipefail
USAGE="usage: bash scripts/reproduce.sh <raw-data-dir> [python]"
# Resolve paths before changing into the project directory.
DATA="$(cd "${1:?$USAGE}" && pwd)"
PY="${2:-}"
[ -n "$PY" ] && PY="$(cd "$(dirname "$PY")" && pwd)/$(basename "$PY")"
cd "$(dirname "$0")/.."
PY="${PY:-.venv/bin/python}"
ARGS=(--data-dir "$DATA" --work-dir work)
source scripts/experiments_all.sh
source scripts/final_members.sh
mkdir -p results/corrected
"$PY" -m pytest tests/test_units.py tests/test_audit_fixes.py -q

"$PY" -m ctr.data.prepare "${ARGS[@]}"
"$PY" -m ctr.features.assemble "${ARGS[@]}" --mode train
"$PY" -m tests.test_units
"$PY" -m tests.test_no_lookahead "${ARGS[@]}"
"$PY" -m ctr.train "${ARGS[@]}" --exp $PRE_MVP $ABLATIONS $RND_FEATURES $RND_NEURAL

# Stage 7: blend members and their seeds on val, then refit on train+val.
for run in $MEMBERS; do
  if [[ "$run" == *_seed* ]]; then
    "$PY" -m ctr.train "${ARGS[@]}" --exp "${run%_seed*}" --seed "${run##*_seed}"
  else
    "$PY" -m ctr.train "${ARGS[@]}" --exp "$run"
  fi
done
"$PY" -m ctr.train "${ARGS[@]}" --exp $EXTRA_FINAL
"$PY" -m ctr.finalize "${ARGS[@]}" --runs $MEMBERS
"$PY" -m ctr.submit "${ARGS[@]}" --val-runs $MEMBERS --test-runs $MEMBERS --out submission_corrected
"$PY" -m ctr.submit "${ARGS[@]}" --val-runs x_xgb x_dcn --test-runs x_xgb x_dcn --out submission_corrected/mlp

# Export actual weights and frozen scoring inputs; verify in a fresh process.
"$PY" -m ctr.bundle "${ARGS[@]}" --mode train_val --runs $MEMBERS \
  --calibration submission_corrected/submission.json --out bundles/final-test
"$PY" -m ctr.predict --bundle bundles/final-test --out submission_corrected/bundle_test_predictions.csv

# Fresh diagnostics for this version; historical results/ and REPORT stay intact.
"$PY" -m ctr.train "${ARGS[@]}" --mode day0 --exp $REHEARSAL
PY="$PY" bash scripts/summarise.sh results/corrected/summary.json
"$PY" -m scripts.segments --runs g4_history x_xgb s_xgb_dcn e_three --out results/corrected/segments.json
"$PY" -m ctr.explain "${ARGS[@]}" --run g4_history --out results/corrected/explain
"$PY" -m ctr.explain "${ARGS[@]}" --run "$EXPLAIN_RUN" --out results/corrected/explain
"$PY" -m ctr.benchmark "${ARGS[@]}" --run x_tabm x_dcn --out results/corrected/explain
"$PY" -m scripts.leak_upper_bound "${ARGS[@]}"
"$PY" -m ctr.tune "${ARGS[@]}" --exp r_pastsim_xgb --trials 40

mkdir -p results/corrected/runs
(cd work/runs && find train train_val day0 -name result.json) | while read -r file; do
  mkdir -p "results/corrected/runs/$(dirname "$file")" && cp "work/runs/$file" "results/corrected/runs/$file"
done
cp work/runs/leak_upper_bound.json results/corrected/leak_upper_bound.json
cp work/runs/tune/r_pastsim_xgb_xgb.json results/corrected/tune_xgb.json

cp work/runs/tune/*_trials.csv results/corrected/
