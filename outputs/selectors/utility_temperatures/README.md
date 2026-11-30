# Utility temperature experiments — completed 2026-11-26

All three selectors are trained and all 1,005 dev top-10 ranking files are validated. Use the explicit temperature directories below; none has been silently selected as the sole winner.

| Directory | Temperature | Dev Evidence F1@3 | Dev Answer F1@3 | Paired difference vs. human (95% CI) |
|---|---:|---:|---:|---:|
| tau0p1 | 0.1 | 33.53 | 46.63 | +0.35 [−0.64, 1.35] |
| tau0p3 | 0.3 | 32.65 | 45.53 | −0.76 [−1.90, 0.37] |
| tau1p0 | 1.0 | 31.95 | 44.79 | −1.50 [−2.78, −0.24] |

The Answer F1 scores and paired differences come from Lanfang's frozen QLoRA generator runs on the development split. See [the dev summary table](https://github.com/RodyXie/generative-ai-project/blob/6026762963069719a3af5a61767b2ff61f64bfec/midway/C_%E4%BA%A4%E4%BB%98_2026-11-27/01_%E4%B8%89%E5%BC%A0%E6%B1%87%E6%8A%A5%E8%A1%A8.md).

Each directory includes selections_utility_dev.jsonl, config.json, train_log.json and eval_dev_k3.json. New tau=0.1/0.3 labels are included alongside their models' records. Tau=1.0 targets and shared BF16 raw scores remain in outputs/selectors/utility. All three trained models and tokenizers are in the complete original ZIP attached to Release utility-three-temperatures-2026-11-26.

## Controls and validation

The same frozen QLoRA Qwen BF16 scores over 2,172 train questions were reused; no new Qwen inference. Same shared selector trainer/model, seed 13, epochs 2, learning rate 2e-5, max_len 256, grad_accum 4, max_cands 64 and save_top 10. Tau=1.0 is the exact previously completed BF16 selector, not retrained. The 0.1/0.3 models were trained subsequently on the GPU workflow; no dev/test data were used for training. One seed per temperature; differences are descriptive, not significance claims.

All artifact checksums were verified. Model weights/tokenizers are present, configurations match except target/output paths, each ranking file has exactly 1,005 unique dev questions with valid sorted top-10 IDs/scores, and every evidence metric was independently reproduced locally.

## How to interpret temperature

The retrospective training-only KL(human || utility) rule favored tau=0.3. Tau=0.1 had the highest dev Answer F1 and was frozen for the held-out test. The dev difference of +0.35 points versus the human selector may be optimistic because it follows selection on dev. Report all three dev runs and use the held-out test for the primary comparison. See [the frozen protocol](https://github.com/RodyXie/generative-ai-project/commit/e404dcc).

## Next steps

C / Lanfang completed the three development runs. The frozen held-out comparison uses the tau=0.1 rankings from the [test handoff](../../test_selector_handoff/TEST_SELECTOR_HANDOFF.md).

A / Yudi: compare human versus each utility selector's choices, evidence positions and question groups. Do not assume the training-KL recommendation predicts dev evidence or QA performance.

The legacy outputs/selectors/utility/selections_utility_dev.jsonl path remains explicitly tau=1.0 for compatibility. For the three-way comparison, use these temperature directories.
