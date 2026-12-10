# Held-out test freeze protocol (frozen 2026-11-30)

The machine-readable [frozen protocol](freeze_protocol_test.json) records input hashes and sign-offs. [Test results](../reports/test_results.md) record what was actually run. The steps below are kept as written at freeze time.

`$C` is the repository root. All scripts are in `$C/test_freeze/` and were rehearsed on dev (section 7).

## 0 · Status: **frozen (2026-11-30 20:47 UTC), run (2026-12-01 00:00–02:59 UTC)**

Result: Gates 0/1/2 all passed; primary contrast +1.60 [+0.57, +2.62] → `above_zero` (utility better). Full results and reading: [test results](../reports/test_results.md). Per the protocol, no contrast, temperature or condition is changed afterwards.

All three members confirmed:
- Lanfang: 11-30;
- Yudi: 11-29, in writing (handoff notes, section 4);
- Rody: 11-30, relayed by Lanfang.

`test_freeze/freeze_protocol_test.json` has status `frozen`; its SHA-256 is `44825e3e9975cf6584e1ef165ea98a64f62854d70eac4ef093bd871352105b6c`. After freezing, `check_rankings.py` enforced every hash and passed again; the 5 local generation code files also matched `code_sha256`.

Hashes of the scoring files (not in the protocol's `code_sha256`; Gate 2 rescores with them):
- `c_evaluate.py`: `6602adfe…`
- `qasper_evaluator.py`: `781aba7c…`
- `compare_utility_dev.py`: `7878f6d8…`

### Input checks before freezing (11-30)

| Input | SHA-256 | Check |
|---|---|---|
| `data/raw/qasper-test-v0.3.json` | `6e29ad41…84e5` | Official release |
| `candidates_test.jsonl` (Yudi) | `dd17ee8a…e57e9` | Matches the report; train/dev not rewritten |
| `questions_test.jsonl` (Yudi) | `3003a5fa…6c87c` | Matches the report |
| `selections_human_test.jsonl` (Yudi) | `eecdf397…f795` | Matches the report; script hash in the manifest matches `yudi/data-selector` `c70ffc5`; the same model reproduces dev byte for byte |
| `selections_utility_test.jsonl` (Rody, τ=0.1) | `d6f115d8…f604` | Matches the report; Rody reports dev top-10 order identical on 1,005/1,005 (score differences ≤0.0001); not independently reproduced by Lanfang |
| `selections_bm25_test.jsonl` (Rody) | `edffad09…870f` | Matches the report; independently reproduced by Lanfang, byte-identical on dev and test |

`check_rankings.py` passed the full check of all three rankings: same candidate pool, same 1,451 questions, 416 papers. All hashes are in `test_freeze/freeze_protocol_test.json`; after sign-off `status` was set to `frozen`, and the scripts enforce these hashes.

Note: Rody's two test rankings were briefly pushed to GitHub (`rody/bm25` `0ecc9e8`), against the agreement not to upload test-derived files; they were later removed. This does not affect the frozen content, since the protocol checks hashes only.

## 1 · Purpose and scope

- **Run once** to answer: with the same frozen generator, does evidence from the human-supervised selector (human) or the generator-supervised selector (utility τ=0.1) give better answers?
- **Also re-check RQ1**: three passages vs. full text (full4k, full16k), and human vs. BM25.
- All dev-based choices (including picking τ=0.1) are finished. Test results are **not used for any choice**.

## 2 · Frozen items (identical to dev)

| Item | Value |
|---|---|
| Generator | `Qwen/Qwen2.5-7B-Instruct` @ `a09a35458c702b33eeacc393d103063234e8bc28` + adapter `outputs/c/qlora-train-3/adapter` (hashes of its 6 files in the JSON; weights `a1f71e18…`) |
| Inference | bfloat16, greedy (`do_sample=False`, `num_beams=1`), at most 128 output tokens, seed 42 |
| Prompt | `c-draft-v1`, SHA `f2df78c0…` |
| Evidence assembly | top-3 (k=3); body paragraphs in document order, captions after body text; selection conditions get no title or abstract; full4k/16k give title, abstract, then body, truncated at 4,096 / 16,384 evidence tokens |
| Code | current hashes of `c_generate.py`, `c_runtime.py`, `c_preflight.py`, `c_prompt.py`, `common.py` (`code_sha256` in the JSON), i.e. the version after `--split` was added on 11-28 |
| Scoring | official QASPER evaluator (`code/third_party/qasper_evaluator.py`, same as in the official test release), Answer F1 and Evidence F1; max over reference answers per question |

## 3 · Inputs (null fields in the JSON filled on 12-01)

| Input | Owner | Requirement | JSON field |
|---|---|---|---|
| Test references `data/raw/qasper-test-v0.3.json` | Lanfang | Official release, SHA `6e29ad41…84e5` (filled) | `gold` |
| `candidates_test.jsonl`, `questions_test.jsonl` | Yudi | Use `process_split` in `data_prep.py` **on test only**, without rewriting train/dev (the script checks train/dev hashes); send the files and hashes to Lanfang and Rody | `processed_sha256` |
| `selections_human_test.jsonl` | Yudi | **The same** human model as dev (`outputs/selectors/human/model/`); the same `candidates_test.jsonl`; top-10 per question, `method: "human"`; report the candidate-file hash | `selections.human` |
| `outputs/selectors/utility/selections_utility_test.jsonl` (the dev file in that folder is τ=1.0; this test file must be τ=0.1) | Rody | **τ=0.1** weights from Release `utility-three-temperatures-2026-11-26`; same candidates; `method: "utility"`; report the candidate-file hash | `selections.utility` |
| `selections_bm25_test.jsonl` | Rody | Same BM25 settings as dev; same candidates; `method: "bm25"`; report the candidate-file hash | `selections.bm25` |

**How to fill**: with all files in place, run from `$C`:

```bash
python3 test_freeze/check_rankings.py --protocol test_freeze/freeze_protocol_test.json --write-hashes
```

Put the printed hashes into the JSON and the candidate hashes each producer reported into `candidates_sha256_reported`, sign, and set `frozen`. Then run again without `--write-hashes`; it must show `passed: true`.

**If Yudi's human model were lost**: it could only be retrained, and both `selections.human.model` in the JSON and the final report would have to say that the test human selector is a retrained version. (Not needed; the original model was used.)

## 4 · Conditions (6 conditions × 1,451 questions, one run)

question-only, full4k, full16k, BM25 top-3, human top-3, utility τ=0.1 top-3.

**Not run**: τ=0.3, τ=1.0, oracle, k=1/5. No further conditions are added on test.

## 5 · Pre-registered contrasts and decision rules

Method: paper-clustered paired percentile bootstrap, 4,000 resamples, seed 20261116, the same implementation as `scripts/compare_utility_dev.py`; `verify_test_run.py` cross-checks the primary contrast with that script.

**Primary contrast**: Answer F1 of utility τ=0.1 − human.

| 95% interval | Conclusion |
|---|---|
| Contains 0 | Both kinds of supervision give evidence the generator answers equally well from; the dev advantage of human at τ=1.0 came from overly flat utility targets, not from human supervision being better |
| Entirely > 0 | Utility (τ=0.1) beats human on test; state that τ was chosen on dev Answer F1 with one seed per setting, and report the effect size |
| Entirely < 0 | Human beats utility (τ=0.1) on test; the dev +0.35 was optimism from dev-based selection |

**Secondary contrasts** (descriptive, to re-check RQ1; no multiple-comparison correction; direction and interval only):
- human − BM25 (dev: +8.32)
- full16k − full4k (dev: +3.66)
- full16k − human (dev: +1.97, interval contains 0)
- human − full4k (dev: +1.69, interval contains 0)

**Not allowed**:
- changing temperature, conditions or contrasts after seeing results;
- re-running because scores look bad;
- dropping questions or reporting a subset;
- promoting a secondary contrast to primary.

## 6 · Run steps (planned for 12-02; actually run 12-01)

1. Lanfang authorizes starting the instance (about 3–5 hours, about $3.5–5) and checks that the security group allows the current IP.
2. Copy the test references, the two test candidate files, the three test rankings and the frozen JSON to the remote paths.
3. **First a 3-question dev rehearsal** (about 5 GPU minutes, no test data):
   ```bash
   bash test_freeze/run_test_six.sh --pilot-dev
   ```
4. **Real run**:
   ```bash
   bash test_freeze/run_test_six.sh test_freeze/freeze_protocol_test.json --shutdown
   ```
   The script runs:
   - **Gate 0**: protocol frozen and signed by all three; bf16 GPU; prompt, adapter, code, data and ranking hashes match the protocol;
   - **Gate 1**: `check_rankings.py`, confirming the three rankings use the same candidate pool and cover the same questions;
   - generation and scoring of human, utility, bm25, question-only, full4k, full16k in turn;
   - **Gate 2**: `verify_test_run.py`.

   The log is `outputs/c/test/run_test_six.log`. With `--shutdown`, the instance powers off 1 minute after the script exits (success or failure), to avoid idle billing.
5. If interrupted: only rerun this script with the same protocol (conditions that already have `run.json` resume automatically); no input may change.
6. Copy results back to `$C/outputs/c/test/`, rerun Gate 2 locally, and confirm the EC2 instance is stopped.

## 7 · Check scripts and dev rehearsal (done 11-28)

| Script | What it checks | Dev rehearsal |
|---|---|---|
| `check_rankings.py` | Processed candidates and questions pass the generator preflight; question and paper counts are as expected; the three rankings cover the same questions, all ids come from the same candidate pool, each question has ≥3 passages, and scores are non-increasing; references match the questions; train/dev files were not rewritten; producers reported the same candidate hash | Valid input passes; missing questions, ids from another paper, hash mismatch when frozen, a rewritten train file, and a different reported candidate hash were all caught (5 cases) |
| `verify_test_run.py` | All 6 runs complete with no missing questions; generator identity, data, code and ranking hashes match the protocol and agree across runs; selection conditions used only the top 3 ranked passages; official rescoring reproduces score files byte for byte; computes the pre-registered contrasts and applies the decision rules | The 6 dev runs (utility τ=0.1) pass, numbers match Table 1, and the primary contrast equals `human_vs_utility.json` (+0.35 [−0.64, 1.35], read as "contains 0"); wrong ranking hash, wrong code hash, altered scores, unfrozen protocol and missing ranking file all fail cleanly (5 cases) |
| `run_test_six.sh` | Gate 0 → Gate 1 → 6 conditions → Gate 2 | Syntax checked; GPU run tested with `--pilot-dev` before the real run |
| `dryrun_protocol_dev.json` | Rehearsal only, not for test | — |

Note: secondary contrasts in the two check scripts use the `compare_utility_dev.py` implementation; interval endpoints differ from Yudi's script by about ±0.1 (e.g. dev human − BM25: [6.20, 10.39] here vs. [6.15, 10.49]). Test results use this implementation throughout.

## 8 · Sign-off

| Member | Confirms | Date |
|---|---|---|
| Lanfang Hai | Frozen items, conditions, contrasts, decision rules, run steps | 2026-11-30 |
| Yudi Guo | Test candidates and human ranking, human model identity | 2026-11-29 |
| Rody Xie | τ=0.1 and BM25 test rankings, candidates used | 2026-11-30 |
