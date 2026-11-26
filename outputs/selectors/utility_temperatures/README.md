# Utility temperature experiments — completed 2026-11-26

All three selectors are trained and all 1,005 dev top-10 ranking files are validated. Use the explicit temperature directories below; none has been silently selected as the sole winner.

| Directory | Temperature | Evidence F1@3 (all dev) | Answer F1 |
|---|---:|---:|---|
| tau0p1 | 0.1 | 33.53 | Pending C |
| tau0p3 | 0.3 | 32.65 | Pending C |
| tau1p0 | 1.0 | 31.95 | Pending C |

Each directory includes selections_utility_dev.jsonl, config.json, train_log.json and eval_dev_k3.json. New tau=0.1/0.3 labels are included alongside their models' records. Tau=1.0 targets and shared BF16 raw scores remain in outputs/selectors/utility. All three trained models and tokenizers are in the complete original ZIP attached to Release utility-three-temperatures-2026-11-26.

## Controls and validation

The same frozen QLoRA Qwen BF16 scores over 2,172 train questions were reused; no new Qwen inference. Same shared selector trainer/model, seed 13, epochs 2, learning rate 2e-5, max_len 256, grad_accum 4, max_cands 64 and save_top 10. Tau=1.0 is the exact previously completed BF16 selector, not retrained. The 0.1/0.3 models were trained subsequently on the GPU workflow; no dev/test data were used for training. One seed per temperature; differences are descriptive, not significance claims.

All artifact checksums were verified. Model weights/tokenizers are present, configurations match except target/output paths, each ranking file has exactly 1,005 unique dev questions with valid sorted top-10 IDs/scores, and every evidence metric was independently reproduced locally.

## How to interpret temperature

Training-only KL(human || utility) analysis favored tau=0.3; dev Evidence F1 favors tau=0.1. These optimize different quantities. Neither establishes the best downstream Answer F1. Report all three, rather than presenting a dev-selected maximum as an independent evaluation. The comparison was added after the original fixed-tau=1.0 run, not pre-run tuning. No test split was used.

## Next steps

C / Lanfang: generate answers separately for all three ranking files with the frozen generator and decoding settings, using top-3 evidence in document order, then evaluate Answer F1. Keep temperature in each output directory/name.

A / Yudi: compare human versus each utility selector's choices, evidence positions and question groups. Do not assume the training-KL recommendation predicts dev evidence or QA performance.

The legacy outputs/selectors/utility/selections_utility_dev.jsonl path remains explicitly tau=1.0 for compatibility. For the three-way comparison, use these temperature directories.
