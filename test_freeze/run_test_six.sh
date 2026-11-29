#!/usr/bin/env bash
# Held-out test: one run of the six frozen conditions on the existing GPU host, from the project root.
# Never starts EC2. With --shutdown it powers the host off when the script exits (success or failure),
# so a crash does not leave the GPU billing; committed questions survive and can be resumed.
#
#   bash test_freeze/run_test_six.sh test_freeze/freeze_protocol_test.json [--shutdown]
#   bash test_freeze/run_test_six.sh --pilot-dev          # 3 dev questions x 6 conditions, ~5 GPU-minutes
#
# Order: check rankings -> generate+score each condition (resumes a condition whose run.json exists)
# -> verify all six -> write outputs/c/test/verify_test_run.json.
set -euo pipefail
PY="${QASPER_PYTHON:-.venv/bin/python}"
export HF_HOME="${HF_HOME:-/home/ubuntu/qasper-model-cache}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONPATH="code${PYTHONPATH:+:$PYTHONPATH}"
CONDITIONS=(human utility bm25 question-only full4k full16k)
MODEL_ARGS=(--k 3 --device cuda --dtype bfloat16 --model Qwen/Qwen2.5-7B-Instruct
            --revision a09a35458c702b33eeacc393d103063234e8bc28
            --adapter outputs/c/qlora-train-3/adapter --max-new-tokens 128 --seed 42 --local-files-only)

if [ "${1:-}" = "--pilot-dev" ]; then
  # Exercises the same code path on 3 dev questions; nothing here touches test data.
  OUT=$(mktemp -d /home/ubuntu/test-pilot.XXXX)
  declare -A SEL=([human]=outputs/selectors/human/selections_human_dev.jsonl
                  [utility]=outputs/selectors/utility_temperatures/tau0p1/selections_utility_dev.jsonl
                  [bm25]=outputs/selectors/bm25/selections_bm25_dev.jsonl)
  for c in "${CONDITIONS[@]}"; do
    extra=(); [ -n "${SEL[$c]:-}" ] && extra=(--selections "${SEL[$c]}")
    "$PY" code/c_generate.py --condition "$c" "${extra[@]}" --question-ids configs/c_qlora_smoke_ids.json \
      --out-dir "$OUT/$c" "${MODEL_ARGS[@]}"
    "$PY" code/c_evaluate.py --gold "$OUT/$c/gold_subset_dev.json" --predictions "$OUT/$c/predictions_${c}_dev.jsonl" \
      --condition "$c" --out-dir "$OUT/$c" --allow-missing >/dev/null
    echo "pilot $c ok"
  done
  echo "pilot outputs in $OUT"
  exit 0
fi

PROTOCOL="${1:?usage: run_test_six.sh <frozen protocol json> [--shutdown]}"
if [ "${2:-}" = "--shutdown" ]; then
  trap 'echo "shutting down host"; sudo shutdown -h +1' EXIT
fi
OUT=outputs/c/test
mkdir -p "$OUT"
exec > >(tee -a "$OUT/run_test_six.log") 2>&1
echo "start $(date -u +%FT%TZ) protocol=$PROTOCOL sha256=$(sha256sum "$PROTOCOL" | cut -d' ' -f1)"

# Gate 0: frozen protocol, frozen identity on this host.
"$PY" - "$PROTOCOL" <<'PY'
import hashlib, json, pathlib, sys
import torch
from c_prompt import PROMPT_SHA256
p = json.loads(pathlib.Path(sys.argv[1]).read_text())
assert p['status'] == 'frozen' and p['split'] == 'test', 'protocol must be frozen and for split test'
assert all(p['signoff'].get(k) for k in ('Lanfang', 'Yudi', 'Rody')), 'all three sign-offs are required'
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'bf16 GPU required'
assert PROMPT_SHA256 == p['generator']['prompt_sha256'], 'prompt changed'
h = lambda path: hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()
for name, exp in p['generator']['adapter_sha256'].items():
    assert h(pathlib.Path(p['generator']['adapter']) / name) == exp, f'adapter file {name}'
for name, exp in p['code_sha256'].items():
    assert h(pathlib.Path('code') / name) == exp, f'code file {name}'
for name, exp in p['processed_sha256'].items():
    assert h(pathlib.Path(p['processed_dir']) / name) == exp, f'processed {name}'
assert h(p['gold']['path']) == p['gold']['sha256'], 'gold file'
for m, spec in p['selections'].items():
    assert h(spec['path']) == spec['sha256'], f'{m} ranking'
print('Gate 0 passed: frozen protocol, adapter, code, data, rankings and bf16 GPU verified.')
PY

# Gate 1: rankings share the candidate pool and cover the same questions.
"$PY" test_freeze/check_rankings.py --protocol "$PROTOCOL" --report "$OUT/check_rankings.json"

sel_path() { "$PY" -c "import json,sys; print(json.load(open(sys.argv[1]))['selections'][sys.argv[2]]['path'])" "$PROTOCOL" "$1"; }
for c in "${CONDITIONS[@]}"; do
  extra=()
  case "$c" in human|utility|bm25) extra=(--selections "$(sel_path "$c")");; esac
  resume=(); [ -f "$OUT/$c/run.json" ] && resume=(--resume)
  echo "== $c $(date -u +%FT%TZ)"
  "$PY" code/c_generate.py --split test --final-test --condition "$c" "${extra[@]}" \
    --out-dir "$OUT/$c" "${MODEL_ARGS[@]}" "${resume[@]}"
  "$PY" code/c_evaluate.py --split test --final-test --gold "$OUT/$c/gold_subset_test.json" \
    --predictions "$OUT/$c/predictions_${c}_test.jsonl" --condition "$c" --out-dir "$OUT/$c" >/dev/null
done

# Gate 2: verify all six and compute the pre-registered contrasts.
"$PY" test_freeze/verify_test_run.py --protocol "$PROTOCOL" --root "$OUT" --out "$OUT/verify_test_run.json"
echo "done $(date -u +%FT%TZ)"
