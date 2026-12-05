#!/usr/bin/env bash
# Run on the existing GPU host, from the project root. Never starts/stops EC2.
# 1) unfine-tuned full4k on all 1,005 dev questions (no adapter)
# 2) adapter oracle on the fixed extractive/abstractive subset
# Both reuse the frozen model, revision, prompt, bfloat16 and greedy decoding.
set -euo pipefail
PY="${QASPER_PYTHON:-.venv/bin/python}"
export HF_HOME="${HF_HOME:-/home/ubuntu/qasper-model-cache}"
export TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export PYTHONPATH="code${PYTHONPATH:+:$PYTHONPATH}"
MODEL=Qwen/Qwen2.5-7B-Instruct
REV=a09a35458c702b33eeacc393d103063234e8bc28
ADAPTER=outputs/c/qlora-train-3/adapter
SUBSET=configs/c_oracle_subset_dev.json
"$PY" - "$ADAPTER" "$SUBSET" <<'PY'
import hashlib,json,pathlib,sys
import torch
from c_prompt import PROMPT_SHA256
adapter,subset=map(pathlib.Path,sys.argv[1:])
h=lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert PROMPT_SHA256=='f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17'
assert h(adapter/'adapter_model.safetensors')=='a1f71e188effd0e211226f232c1a7dc7b6eb6bb960bb028a6be0d2f593048715'
assert h(adapter/'adapter_config.json')=='3aabd12395923726912cbb124725b0254d3dbc8e171d7a42dada5d4231528ac6'
c=json.loads(pathlib.Path('outputs/c/qlora-dev/human/run.json').read_text())['resume_contract']['comparison']
for name,expected in c['code_sha256'].items():
    assert h(pathlib.Path('code')/name)==expected, name
for name,expected in c['data_sha256'].items():
    assert h(pathlib.Path('data/raw' if name=='qasper-dev-v0.3.json' else 'data/processed')/name)==expected, name
s=json.loads(subset.read_text())
assert s['source_questions_sha256']==c['data_sha256']['questions_dev.jsonl'] and len(s['question_ids'])==746
print('Frozen adapter, code, data, prompt, oracle subset, and BF16 GPU verified.')
PY
run() {  # out-dir, then c_generate args
  local out=$1; shift
  local resume=()
  if [ -e "$out" ]; then test -f "$out/run.json"; resume=(--resume); fi
  "$PY" code/c_generate.py --device cuda --dtype bfloat16 --model "$MODEL" --revision "$REV" \
    --max-new-tokens 128 --seed 42 --local-files-only --out-dir "$out" "$@" "${resume[@]}"
}
OUT=outputs/c/full4k-unfine-tuned
run "$OUT" --condition full4k
"$PY" code/c_evaluate.py --gold "$OUT/gold_subset_dev.json" \
  --predictions "$OUT/predictions_full4k_dev.jsonl" --condition full4k --out-dir "$OUT"
OUT=outputs/c/qlora-dev/oracle
run "$OUT" --condition oracle --adapter "$ADAPTER" --question-ids "$SUBSET"
"$PY" code/c_evaluate.py --gold "$OUT/gold_subset_dev.json" \
  --predictions "$OUT/predictions_oracle_dev.jsonl" --condition oracle --out-dir "$OUT"
echo ALL_DONE
