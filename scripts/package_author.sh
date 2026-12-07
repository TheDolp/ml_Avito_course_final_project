#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo 'Usage: bash scripts/package_author.sh DATA_DIR ORIGINAL_WORK_DIR OUTPUT_DIR' >&2
  exit 2
fi
DATA="$1"
AUTHOR_WORK="$2"
OUTPUT="$3"
PYTHON_BIN="${PYTHON_BIN:-python}"
if [ -e "$OUTPUT" ]; then
  echo 'Choose a new output directory; existing outputs are never overwritten.' >&2
  exit 2
fi
mkdir -p "$OUTPUT"
source scripts/final_members.sh
for SPLIT in val test; do
  if [ "$SPLIT" = val ]; then MODE=train; CSV=val_predictions.csv; else MODE=train_val; CSV=sample_submission.csv; fi
  "$PYTHON_BIN" -m ctr.package_original --data-dir "$DATA" --work-dir "$AUTHOR_WORK" \
    --runs $MEMBERS --mode "$MODE" --calibration submission/submission.json --out "$OUTPUT/final-$SPLIT"
  "$PYTHON_BIN" -m ctr.predict --bundle "$OUTPUT/final-$SPLIT" --out "$OUTPUT/$CSV" --reference "submission/$CSV"
  tar -czf "$OUTPUT/final-$SPLIT.tar.gz" -C "$OUTPUT" "final-$SPLIT"
done
"$PYTHON_BIN" -m scripts.ensemble_ablation --data-dir "$DATA" --work-dir "$AUTHOR_WORK" --out "$OUTPUT/model_ablations.json"
"$PYTHON_BIN" - "$OUTPUT" <<'PY'
import hashlib,json,sys
from pathlib import Path
root=Path(sys.argv[1]); result={}
for p in sorted(root.glob('*.tar.gz')):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    result[p.name]={'bytes':p.stat().st_size,'sha256':h.hexdigest()}
(root/'SHA256.json').write_text(json.dumps(result,indent=2)+'\n')
(root/'READY.txt').write_text('Original author checkpoints passed restore and reference CSV checks.\n')
PY
