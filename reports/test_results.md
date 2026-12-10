# Held-out test results (2026-12-01, run once under the frozen protocol)

**Run**: 2026-12-01 00:00–02:59 UTC on AWS g5.xlarge (A10G). Protocol: `test_freeze/freeze_protocol_test.json` (frozen, SHA `44825e3e…105b6c`). Gate 0 (frozen identities and hashes), Gate 1 (ranking checks: 1,451 questions / 416 papers) and Gate 2 (result checks) all passed with `failures: []`.

**Verification**:
- After the run the script shut the instance down (`--shutdown`). On 12-01 all 57 output files were pulled back and matched the remote SHA-256 one by one.
- Re-running `verify_test_run.py` locally under the same protocol gave byte-identical results apart from timestamps.
- Copies of the checks: [`data/test_verify_test_run.json`](data/test_verify_test_run.json), [`data/test_check_rankings.json`](data/test_check_rankings.json). Per-question test outputs are kept locally and not committed.

Generator, prompt and decoding are identical to dev (QLoRA-Qwen; see [the results summary](results.md)). Scores are percentages. Intervals are paper-clustered paired bootstrap 95% intervals (4,000 resamples, seed 20261116) and **reflect question sampling only, not selector training randomness**.

## 1 · Six conditions (1,451 questions / 416 papers)

| Condition | Answer F1 | Evidence F1 | Hit 128-token cap | Empty answers | Mean evidence tokens | Dev Answer F1 (reference) |
|---|---:|---:|---:|---:|---:|---:|
| question-only | 20.27 | — | 82 | 0 | 0 | 16.08 |
| full4k | 54.04 | — | 12 | 0 | 3,728 | 44.60 |
| full16k | **57.95** | — | 16 | 0 | 5,268 | 48.25 |
| BM25 top-3 | 41.75 | 20.23 | 8 | 0 | 391 | 37.96 |
| human top-3 | 54.00 | **38.76** | 15 | 0 | 396 | 46.28 |
| utility top-3 (τ=0.1) | 55.60 | 37.44 | 13 | 0 | 425 | 46.63 |

Test scores are about 8–10 points higher than dev across all conditions. This is a difference between question sets, so absolute scores should not be compared across splits; only paired differences within a split are compared. Full-text conditions select no passages, so Evidence F1 does not apply.

## 2 · Pre-registered contrasts

| Contrast | Difference | Paired interval | Same contrast on dev |
|---|---:|---|---|
| **utility τ=0.1 − human (primary)** | **+1.60** | **[+0.57, +2.62]** | +0.35 [−0.64, 1.35] |
| human − BM25 | +12.25 | [+10.29, +14.18] | +8.32 [6.15, 10.49] |
| full16k − full4k | +3.91 | [+2.56, +5.29] | +3.66 [2.22, 5.10] |
| full16k − human | +3.95 | [+2.00, +5.94] | +1.97 |
| human − full4k | −0.04 | [−2.31, +2.19] | +1.69 [−0.74, 4.13] |

The primary contrast was computed by two separate implementations (`verify_test_run.py` and `scripts/compare_utility_dev.py --split test`) with identical results.

## 3 · Reading under the frozen rule

The primary interval lies entirely above zero, which is the **"utility better"** branch of protocol section 5:

> Utility (τ=0.1) beats human on test. State that τ was chosen on dev Answer F1 and that each setting was trained with one seed, and report the effect size.

Conclusions:
1. **RQ2**: with the generator fixed, a selector supervised by generator utility (τ=0.1) scores 1.60 Answer F1 points higher than a human-supervised selector on a test set used for no choice (interval +0.57 to +2.62).
2. **Human-like is not the same as useful, again on test**: utility's Evidence F1 is 1.3 points lower than human's, yet its Answer F1 is 1.6 points higher. Passages that agree more with the annotation did not help Qwen answer better.
3. **Selection vs. reading the full text**:
   - On test, three selected passages (human or utility) match full4k.
   - full16k beats human by 3.95 [2.00, 5.94] and utility by about 2.3.
   - So for this generator, reading a long prefix is still best when it fits. Selection's value is reaching full4k quality with about 1/9 of the evidence tokens (about 400 vs. 3,728).
4. human − BM25 (+12.25) and full16k − full4k (+3.91) point the same way as on dev and are both significant.

Caveats:
- τ=0.1 was picked on dev among three temperatures; human had no dev-based choice. The test result removes the bias of choosing and evaluating on the same data, but it is still **one temperature and one seed**, and the interval excludes training randomness.
- The effect (1.6 points) is significant but small, far below the roughly 10-point gap between the oracle and either selector on dev. The main bottleneck is still picking the right evidence.
- Only one generator (QLoRA-Qwen, which saw human evidence during training) was used; the result may not transfer to other generators.
- Subgroup analyses (4k truncation, figure/table questions) were not pre-registered; any test version would be exploratory.

## 4 · Run log

- Human started at 00:00:10. The conditions finished in turn; everything completed at 02:59:50, Gate 2 passed, and the instance shut down at 03:00:58.
- The local sync script pulled successfully at 00:00, 01:00 and 02:00. The 03:00:42 pull fell in the shutdown minute, could not reconnect, and exited as designed. On 12-01 at 04:57 the instance was restarted, all files were pulled and checked, and it was stopped again. No resume was needed and no condition ran twice.
