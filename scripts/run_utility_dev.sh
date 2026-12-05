#!/usr/bin/env bash
# Run on the existing GPU host, from the project root. Never starts/stops EC2.
set -euo pipefail
PY="${QASPER_PYTHON:-.venv/bin/python}"
export HF_HOME="${HF_HOME:-/home/ubuntu/qasper-model-cache}"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONPATH="code${PYTHONPATH:+:$PYTHONPATH}"
OUT=outputs/c/qlora-dev/utility
SEL=outputs/selectors/utility/selections_utility_dev.jsonl
HUMAN=outputs/c/qlora-dev/human/run.json
"$PY" - "$SEL" "$HUMAN" <<'PY'
import hashlib,json,pathlib,sys
import torch
from c_prompt import PROMPT_SHA256
sel,human=map(pathlib.Path,sys.argv[1:])
assert hashlib.sha256(sel.read_bytes()).hexdigest()=='9b6dba0c221462cc8654ed4bc99f433f88c58fe19d6459566f3ebfc016d59af4'
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
assert PROMPT_SHA256=='f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17'
r=json.loads(human.read_text()); assert r['status']=='complete' and r['completed_questions']==1005
c=r['resume_contract']['comparison']
assert c['dtype']=='bfloat16' and c['revision']=='a09a35458c702b33eeacc393d103063234e8bc28'
assert c['generation']=={'do_sample':False,'num_beams':1,'max_new_tokens':128,'seed':42}
for name,expected in c['adapter_sha256'].items():
 assert hashlib.sha256((pathlib.Path(c['adapter'])/name).read_bytes()).hexdigest()==expected, name
for name,expected in c['data_sha256'].items():
 path=pathlib.Path('data/raw' if name=='qasper-dev-v0.3.json' else 'data/processed')/name
 assert hashlib.sha256(path.read_bytes()).hexdigest()==expected, name
for name,expected in c['code_sha256'].items():
 assert hashlib.sha256((pathlib.Path('code')/name).read_bytes()).hexdigest()==expected, name
print('Frozen human run, adapter, data, code, utility selection, and BF16 GPU verified.')
PY
resume=()
if [ -e "$OUT" ]; then
  test -f "$OUT/run.json"
  resume=(--resume)
fi
"$PY" code/c_generate.py --condition utility --device cuda --dtype bfloat16 \
  --model Qwen/Qwen2.5-7B-Instruct \
  --revision a09a35458c702b33eeacc393d103063234e8bc28 \
  --adapter outputs/c/qlora-train-3/adapter --max-new-tokens 128 --seed 42 \
  --k 3 --local-files-only --selections "$SEL" --out-dir "$OUT" "${resume[@]}"
"$PY" code/c_evaluate.py --gold "$OUT/gold_subset_dev.json" \
  --predictions "$OUT/predictions_utility_dev.jsonl" --condition utility --out-dir "$OUT"
"$PY" scripts/compare_utility_dev.py --root outputs/c/qlora-dev \
  --output outputs/c/qlora-dev/human_vs_utility.json
