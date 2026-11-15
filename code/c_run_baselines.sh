#!/usr/bin/env bash
# Run inside an allocated single-GPU job (ACCESS) or a GPU server (AWS).
# This script does not request, launch, or pay for any computing resource.
set -euo pipefail
C_PYTHON_BIN="${C_PYTHON_BIN:-python}"
C_MODEL_CONFIG="${C_MODEL_CONFIG:-configs/c_baseline_draft.json}"
C_RUN_ROOT="${C_RUN_ROOT:-outputs/c/baselines-v2}"
C_BM25_SELECTIONS="${C_BM25_SELECTIONS:-outputs/selectors/bm25/selections_bm25_dev.jsonl}"
"$C_PYTHON_BIN" code/c_preflight.py --selections "$C_BM25_SELECTIONS" --method bm25
"$C_PYTHON_BIN" -c 'import torch; assert torch.cuda.is_available(), "Run inside a GPU allocation, not a login node"'
for C_CONDITION in question-only full16k bm25; do
  C_RUN_DIR="$C_RUN_ROOT/$C_CONDITION"
  C_EXTRA_ARGS=()
  if [[ "$C_CONDITION" == bm25 ]]; then
    C_EXTRA_ARGS+=(--selections "$C_BM25_SELECTIONS")
  fi
  if [[ -f "$C_RUN_DIR/run.json" ]]; then
    C_EXTRA_ARGS+=(--resume)
  fi
  "$C_PYTHON_BIN" code/c_generate.py --condition "$C_CONDITION" \
    --config "$C_MODEL_CONFIG" --device cuda --out-dir "$C_RUN_DIR" "${C_EXTRA_ARGS[@]}"
done
"$C_PYTHON_BIN" code/c_summarize.py --runs "$C_RUN_ROOT/question-only" "$C_RUN_ROOT/full16k" \
  "$C_RUN_ROOT/bm25" --output "$C_RUN_ROOT/midway_baselines_dev.csv"
