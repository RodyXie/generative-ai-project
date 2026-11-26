# Training-only utility temperature comparison

Date: 2026-11-26. This analysis was added after the original fixed-tau=1.0 BF16 run. It must not be described as temperature selection completed before that run or as a held-out tuning experiment.

## Agreed selection rule

Among {0.1, 0.3, 1.0}, select the lowest macro-averaged KL(human targets || utility softmax) across all 2,172 eligible training questions. Each question has equal weight. All candidates are included, before the shared trainer's max_cands=64 restriction. Human targets average evidence across all eligible human annotations. The rule was agreed before computing this comparison. No dev/test input or evaluation metric was used by the comparison code.

| Temperature | Mean KL (lower better) | Probability on human evidence | Entropy (nats) | Top-3 probability |
|---|---:|---:|---:|---:|
| 0.1 | 3.634216 | 0.671228 | 0.827748 | 0.863474 |
| **0.3** | **1.848642** | 0.547431 | 1.737056 | 0.671672 |
| 1.0 | 2.334996 | 0.172171 | 3.575945 | 0.245748 |

**Selected: tau=0.3 under this criterion.** Tau=0.1 gives greater aggregate probability to the human-evidence set but can severely penalize individual human-positive candidates; these objectives are different. Temperature does not change raw utility rankings, so top-k hit rate cannot select between temperatures.

This criterion optimizes human-label alignment on training data. It does not establish the best Answer F1, held-out generalization, or prove that the earlier result was caused by flat targets. The analysis is retrospective and uses human labels for calibration; disclose that explicitly. Original utility scores use the first eligible reference answer, while human targets aggregate all eligible annotations.

## Files and status

- comparison.json: method, input hashes, aggregate results, selected temperature.
- comparison.csv and per_question.csv: aggregate and per-question statistics.
- targets_utility_train_tau0p3.jsonl: new 2,172-question labels from existing BF16 raw scores. No new Qwen inference was needed.
- code/compare_utility_temperatures.py: reproducible train-only comparison.

All 6,516 per-question KL calculations were independently checked using NumPy float64; targets have complete coverage and sum to one.

**The selector currently in outputs/selectors/utility was trained with tau=1.0. It has NOT yet been replaced.** To adopt tau=0.3, train the same shared selector with these new targets and unchanged hyperparameters, export and validate all 1,005 dev top-10 rankings, then hand the updated file to C. Do not label the existing tau=1.0 model/rankings as tau=0.3. C should use the chosen final version for answer generation; do not pick temperatures based on dev Answer F1.
