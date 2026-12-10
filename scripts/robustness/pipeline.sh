#!/bin/bash
# Run as executed on the A10G on 2026-12-10. The scripts lived in ~/qasper-pilot/robustness_scripts/ there
# (scripts/ was not writable); in this repo they are in scripts/robustness/.
# Remaining robustness-check steps, run from ~/qasper-pilot. Each step waits for what it needs.
set -uo pipefail
cd ~/qasper-pilot
export HF_HOME=/home/ubuntu/qasper-model-cache TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1 PYTHONPATH=code PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=.venv/bin/python; R=outputs/robustness; T=$R/inputs
log(){ echo "[$(date -u +%H:%M:%S)] $*"; }
waitfor(){ while pgrep -f "$1" >/dev/null; do sleep 15; done; }
train(){ # name extra-args...
  local name=$1; shift
  setsid nohup $PY robustness_scripts/train_selector_variant.py "$@" --name utility --out_dir $R/$name --device cuda \
    < /dev/null > $R/${name%%_*}_train.log 2>&1 &
}
gen(){ # name
  local name=$1 root=$R/gen/$1
  mkdir -p $root; ln -sfn ~/qasper-pilot/outputs/c/qlora-dev/human $root/human
  log "generate $name"
  $PY code/c_generate.py --condition utility --device cuda --dtype bfloat16 --model Qwen/Qwen2.5-7B-Instruct \
    --revision a09a35458c702b33eeacc393d103063234e8bc28 --adapter outputs/c/qlora-train-3/adapter \
    --max-new-tokens 128 --seed 42 --k 3 --local-files-only \
    --selections $R/$name/utility/selections_utility_dev.jsonl --out-dir $root/utility > $R/gen_$name.log 2>&1 || { log "generation $name FAILED"; return 1; }
  $PY code/c_evaluate.py --gold $root/utility/gold_subset_dev.json --predictions $root/utility/predictions_utility_dev.jsonl \
    --condition utility --out-dir $root/utility >> $R/gen_$name.log 2>&1
  $PY scripts/compare_utility_dev.py --root $root --output $root/human_vs_utility.json >> $R/gen_$name.log 2>&1
  log "done $name: $(cat $root/utility/metrics_utility_dev.json | head -c 300)"
}
log "waiting for scorer"; waitfor score_extra_references
$PY robustness_scripts/build_multiref_targets.py --targets $T/targets_utility_tau0p1.jsonl --extra $R/C_extra_scores.jsonl \
  --out $T/targets_utility_tau0p1_multiref.jsonl --report $R/C_targets_report.json
log "C targets: $(tr -d '\n ' < $R/C_targets_report.json)"
rm -rf $R/B_same_subset; train B_same_subset --targets $T/targets_utility_tau0p1.jsonl --human-targets $T/targets_human_train.jsonl
log "started B"; sleep 30
waitfor A_control; log "A finished"
gen A_control
waitfor B_same_subset; log "B finished"
train C_multiref --targets $T/targets_utility_tau0p1_multiref.jsonl; log "started C"; sleep 30
gen B_same_subset
waitfor C_multiref; log "C finished"
gen C_multiref
log "ALL DONE"
