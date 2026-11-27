#!/bin/bash
# Validate a finished adapter, then run one 3-question smoke test.
# Refuses to run twice for the same manifest. Does not start training.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
manifest="${1:-outputs/c/qlora-train/manifest.json}"
adapter="${2:-outputs/c/qlora-train/adapter}"
out="${3:-outputs/c/qlora-smoke}"
cd "$root"
python3 scripts/validate_qlora_manifest.py "$manifest" "$adapter"
marker="$out/smoke-complete.json"
if [ -f "$marker" ]; then
  echo "smoke test already completed: $marker"
  exit 0
fi
if [ -z "${QLO_SMOKE_QUESTION_IDS:-}" ]; then
  echo "Set QLO_SMOKE_QUESTION_IDS to a file of exactly 3 development question ids. No smoke test was started."
  exit 2
fi
count="$(grep -cve '^[[:space:]]*$' "$QLO_SMOKE_QUESTION_IDS")"
[ "$count" = 3 ] || { echo "question id file must contain exactly 3 ids, found $count"; exit 2; }
mkdir -p "$out"
# question-only does not need a selection file. The GPU must be free; this script does not check a remote GPU.
python3 code/c_generate.py \
  --condition question-only \
  --question-ids "$QLO_SMOKE_QUESTION_IDS" \
  --adapter "$adapter" \
  --device cuda \
  --local-files-only \
  --out-dir "$out/question-only"
python3 - <<PY
import json
from pathlib import Path
out = Path("$out")
record = {
    "manifest": "$manifest",
    "adapter": "$adapter",
    "question_ids": Path("$QLO_SMOKE_QUESTION_IDS").read_text().split(),
    "status": "complete",
}
(out / "smoke-complete.json").write_text(json.dumps(record, indent=2) + "\n")
print("smoke test recorded")
PY
