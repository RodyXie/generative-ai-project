# QASPER results (dev checked 2026-11-28; test added 2026-12-01)

## Table 0 · Held-out test (1,451 questions / 416 papers, frozen protocol, run once)

| Condition | Test Answer F1 | Test Evidence F1 | Dev Answer F1 |
|---|---:|---:|---:|
| question-only | 20.27 | — | 16.08 |
| full4k | 54.04 | — | 44.60 |
| full16k | **57.95** | — | 48.25 |
| BM25 top-3 | 41.75 | 20.23 | 37.96 |
| human top-3 | 54.00 | **38.76** | 46.28 |
| utility top-3 τ=0.1 | 55.60 | 37.44 | 46.63 |

| Pre-registered contrast (test) | Difference | Paired interval |
|---|---:|---|
| **utility τ=0.1 − human (primary)** | **+1.60** | **[+0.57, +2.62]** → "utility better" under the frozen rule |
| human − BM25 | +12.25 | [+10.29, +14.18] |
| full16k − full4k | +3.91 | [+2.56, +5.29] |
| full16k − human | +3.95 | [+2.00, +5.94] |
| human − full4k | −0.04 | [−2.31, +2.19] |

Source: `data/test_verify_test_run.json` (Gate 2 output, reproduced locally). Reading, caveats and run log: [test_results.md](test_results.md). Absolute scores are not comparable across splits (test is about 8–10 points higher overall); only paired differences within a split are compared.

**Tables 1–4 below are all from dev.**

---

**All numbers below are dev.** τ=0.1 was chosen by Answer F1 after seeing these dev scores, so its dev score is optimistic; the human selector had no dev-based choice. The final human vs. τ=0.1 comparison is the single frozen test run.

All scores are Answer F1 in percent. "Clustered interval" means a paper-resampled paired bootstrap 95% interval (4,000 resamples, seed 20261116). **Intervals reflect question sampling only, not selector training randomness**: each temperature was trained with one seed.

Generator shorthand: **QLoRA-Qwen** = `Qwen/Qwen2.5-7B-Instruct` @ `a09a3545…` + adapter `qlora-train-3` (weights SHA `a1f71e18…`), bfloat16, prompt `c-draft-v1` (SHA `f2df78c0…`), greedy, at most 128 output tokens, seed 42. The `run.json` of all six conditions, the two added temperatures and the oracle confirm these identity fields (see `data/verify.json` and `c_verify.json` in each temperature folder).

Paths are relative to the repository root. Source commits before the merge into `main`: lanf `ed9d56dcd7`, yudi/data-selector `abb645569d`, rody/bm25 `700a8ada2a`.

**Interval sources**: human − utility intervals always come from `human_vs_utility.json` in each run folder (`scripts/compare_utility_dev.py`, one implementation). Other contrasts use Yudi's script or `scripts/verify_temperature_run.py`, as noted. Endpoints differ by about ±0.04 between implementations.

---

## Table 1 · Main results (QLoRA-Qwen, 1,005 questions / 281 papers)

| Condition | Input | Answer F1 | Evidence F1 | Hit 128-token cap | Empty | Mean evidence tokens |
|---|---|---:|---:|---:|---:|---:|
| question-only | question only | 16.08 | — | 61 | 0 | 0 |
| full4k | title + abstract + full text, first 4,096 evidence tokens | 44.60 | — | 12 | 0 | 3,777 |
| full16k | same, first 16,384 evidence tokens | **48.25** | — | 11 | 0 | 5,357 |
| BM25 top-3 | Rody's BM25 ranking | 37.96 | 17.44 | 10 | 0 | 399 |
| human top-3 | Yudi's human-supervised selector | 46.28 | 35.33 | 16 | 0 | 415 |
| utility top-3 (**τ=0.1, final**) | Rody's utility selector | 46.63 | 33.53 | 14 | 0 | 447 |
| utility top-3 (τ=0.3, chosen by train-set KL rule) | same | 45.53 | 32.65 | 14 | 0 | 449 |
| utility top-3 (τ=1.0, original) | same | 44.79 | 31.95 | 13 | 0 | 457 |

**Inputs**: top-3 and oracle conditions see only the selected passages, not the title or abstract. Passages are in document order, **with figure and table captions after body paragraphs** (`code/c_prompt.py:47`). Full-text conditions use the same order, so 4k truncation cuts all captions first. Annotated evidence never comes from the abstract (0 of 2,808 evidence items), but the abstract gives full-text conditions extra context.

| Paired contrast | Difference | Clustered interval | Source |
|---|---:|---|---|
| utility τ=0.1 − human | +0.35 | [−0.64, 1.35] | `outputs/c/utility-temperatures/tau0p1/human_vs_utility.json` |
| utility τ=0.3 − human | −0.76 | [−1.90, 0.37] | `outputs/c/utility-temperatures/tau0p3/human_vs_utility.json` |
| utility τ=1.0 − human | −1.50 | [−2.78, −0.24] | `outputs/c/qlora-dev/human_vs_utility.json` |
| τ=0.1 − τ=1.0 | +1.84 | [0.67, 3.12] | `tau0p1/c_verify.json` |
| τ=0.3 − τ=1.0 | +0.74 | [−0.31, 1.90] | `tau0p3/c_verify.json` |
| τ=0.1 − τ=0.3 | +1.10 | [0.30, 1.95] | computed separately on 11-28 (same seed and paper clustering) |
| human − BM25 | +8.32 | [6.15, 10.49] | Yudi's `analysis_rq1.py` |
| full16k − full4k | +3.66 | [2.22, 5.10] | Yudi's `analysis_rq1.py` |

**How to read**:
- "Human beats utility" **holds only at τ=1.0**. At τ=0.3 and τ=0.1 the two are indistinguishable on dev, so the conclusion is sensitive to the temperature of the utility targets.
- τ=0.1 is significantly better than τ=1.0 and τ=0.3, but each temperature has one seed, so this order could change with the seed.
- τ=0.1 is the best of three picked on dev, so its +0.35 over human is **an optimistic estimate**; it does not show utility ties or beats human on dev.
- **Evidence length is not matched**: all three utility selectors give 8–10% more evidence than human (447–457 vs. 415 tokens). Table 4a shows length does not explain the difference: τ=0.1 ties human (0.00) on the 382 questions where its evidence is longer, and per-question token and score differences are almost uncorrelated (Spearman −0.02).
- **Scores by question type**: the `*_f1_percent` and `*_count` type columns in the CSV follow the official evaluator, which assigns a type by the best-scoring reference, so type composition differs by condition and **cannot be compared across conditions**. Use the fixed type (Yudi's `per_question.csv`, by first reference) for that.

**Checks**: each condition has 1,005 unique question_ids and identical question sets; per-question means match the metrics JSON to 0.01; ranking hashes in each top-3 `run.json` match the ranking files (τ=0.1 `ae3f4515…`, τ=0.3 `8becb865…`, τ=1.0 `9b6dba0c…`). The passages used in generation equal the top 3 of each ranking.

**Sources**: `outputs/c/qlora-dev/qlora_dev_with_utility.csv` (six conditions, utility at τ=1.0); `outputs/c/utility-temperatures/{tau0p3,tau0p1}/`; per-question files are `{predictions,scores,records}_*_dev.jsonl` in each folder. Check scripts: `scripts/verify_tables.py`, `scripts/verify_temperature_run.py`.

**Unfine-tuned reference** (same base model without the adapter, 1,005 questions; not directly subtractable from the table above): question-only 13.98, full4k 41.32, full16k 43.28, BM25 31.73, human 40.05 (`reports/baseline_dev.csv`, `outputs/c/full4k-unfine-tuned/metrics_full4k_dev.json`; per-question files in `outputs/c/full-dev/`).

**k sensitivity** (unfine-tuned Qwen, 1,005 questions; utility has evidence metrics only, no Answer F1)

| k | human | BM25 | human − BM25 [clustered interval] |
|---:|---:|---:|---|
| 1 | 35.93 | 25.30 | 10.63 [8.52, 12.77] |
| 3 | 40.05 | 31.73 | 8.32 [6.06, 10.41] |
| 5 | 40.40 | 35.10 | 5.30 [3.34, 7.27] |

Source: `outputs/c/k-unfine-tuned/{k1,k5}.csv`, `c_paper_bootstrap.json`; k=3 from the unfine-tuned table.

---

## Table 2 · 4k truncation and evidence position (QLoRA-Qwen, 1,005 questions)

Groups are defined by Yudi (`code/analysis_rq1.py`): "human evidence" is the evidence of each question's first eligible reference; "truncated" checks directly whether that evidence text appears in full in the actual full4k input. The three utility columns were produced locally with the same script; the other columns match Yudi's committed `rq1_qlora.json` cell for cell.

| Group | n | q-only | full4k | full16k | BM25 | human | utility τ=0.1 | τ=0.3 | τ=1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 1005 | 16.08 | 44.60 | 48.25 | 37.96 | 46.28 | 46.63 | 45.53 | 44.79 |
| Evidence fully in 4k prefix | 675 | 16.38 | 49.32 | 49.87 | 39.26 | 50.14 | 50.29 | 49.47 | 48.21 |
| **Evidence cut by 4k** | 226 | 18.71 | **23.51** | 38.83 | 31.87 | 38.81 | 39.80 | 37.87 | 37.40 |
| Evidence in first third | 273 | 20.00 | 49.07 | 49.08 | 42.15 | 51.25 | 50.11 | 48.99 | 48.55 |
| Evidence in middle third | 263 | 14.31 | 46.19 | 49.02 | 35.67 | 49.24 | 50.26 | 49.04 | 47.01 |
| Evidence in last third | 299 | 15.44 | 35.72 | 44.99 | 34.81 | 44.37 | 45.74 | 44.70 | 43.80 |
| Caption-only evidence | 66 | 21.88 | 35.99 | 40.86 | 36.48 | 36.51 | 35.86 | 35.12 | 34.52 |
| No eligible human evidence | 104 | 8.43 | 59.79 | 58.21 | 42.78 | **37.48** | 37.74 | 36.55 | 38.65 |

| Paired difference (Yudi's script) | Subset | Difference | Clustered interval |
|---|---|---:|---|
| human − full4k | all 1005 | +1.69 | [−0.74, 4.13] |
| human − full4k | evidence intact 675 | +0.82 | [−1.80, 3.52] |
| human − full4k | **evidence cut 226** | **+15.30** | **[10.60, 20.12]** |
| full16k − human | evidence fully in 16k, 897 | −0.22 | [−2.43, 1.96] |
| utility τ=0.1 − human | intact 675 / cut 226 | +0.15 / +0.99 | [−1.02, 1.33] / [−1.41, 3.47] |
| utility τ=0.3 − human | intact 675 / cut 226 | −0.67 / −0.95 | [−2.10, 0.76] / [−3.45, 1.46] |
| utility τ=1.0 − human | intact 675 / cut 226 | −1.93 / −1.41 | [−3.48, −0.43] / [−4.24, 1.34] |

**Notes**:
1. The truncated group is mostly long papers with late evidence, a selected subset; read 15.30 as "the 4k prefix's loss on these questions".
2. On the 104 questions without eligible evidence (mostly unanswerable), all three-passage conditions trail full text. In the code, unanswerable questions appear in training only with a full4k context, so the generator never saw "three passages + unanswerable" (`code/c_qlora_sft.py:66-72`).
3. The overall +1.69 hides these two opposite effects.
4. 16k cuts evidence for only 4 questions; not interpreted separately.

**Figure/table vs. text questions** (Answer F1 / Evidence F1, from `rq3/rq3_candidate_pool_k3.csv`, no intervals):

| Group | n | human | τ=0.1 | τ=0.3 | τ=1.0 | Evidence F1: human / τ=0.1 |
|---|---:|---:|---:|---:|---:|---|
| Cites a figure or table | 164 | 34.68 | 33.54 | 32.11 | 31.81 | 34.86 / 27.40 |
| Text evidence only | 841 | 48.55 | 49.18 | 48.14 | 47.32 | 35.42 / 34.73 |

On figure/table questions, utility (τ=0.1) has 7.5 lower Evidence F1 than human but only 1.1 lower Answer F1, supporting Yudi's guess that captions alone help little.

Sources: `data/rq1_qlora_with_utility.json` (τ=1.0) and `rq1_groups_utility` in each temperature folder's `c_verify.json`; Yudi's originals are `outputs/analysis/rq1_qlora.json` and the RQ1 notes in `outputs/analysis/`.

---

## Table 3 · Human-evidence oracle on a fixed subset (QLoRA-Qwen, 793 questions / 268 papers)

The question list is `outputs/c/oracle-first-eligible-dev-ids.json`: questions whose first eligible reference is extractive or abstractive. The oracle gets that reference's annotated evidence. Other conditions are filtered from their 1,005-question scores using this list; the 793 ids were asserted unique and identical to the oracle's scores.

| Condition | Answer F1 (793) |
|---|---:|
| **human oracle (annotated evidence)** | **53.29** |
| full16k | 42.29 |
| full4k | 37.45 |
| human top-3 | 43.15 |
| utility top-3 τ=0.1 | 43.43 |
| utility top-3 τ=0.3 | 42.44 |
| utility top-3 τ=1.0 | 41.61 |
| BM25 top-3 | 32.41 |
| question-only | 11.07 |

| Paired difference (793) | Difference | Clustered interval |
|---|---:|---|
| oracle − human | +10.14 | [7.79, 12.50] |
| oracle − utility τ=1.0 | +11.68 | [9.29, 14.22] |
| oracle − utility τ=0.1 | +9.86 | not computed |
| oracle − full16k | +10.99 | [8.49, 13.57] |
| utility τ=0.1 − human | +0.28 | [−0.82, 1.50] |
| utility τ=0.3 − human | −0.71 | [−1.99, 0.62] |
| utility τ=1.0 − human | −1.54 | [−3.03, −0.10] |

- The oracle uses the same adapter hash and decoding. Among these 793, the official type counts score 10 as "none": the list only requires the first reference to be answerable, and other annotators may still have marked the question unanswerable.
- The 746 questions in `configs/c_oracle_subset_dev.json` use a stricter definition (every reference extractive or abstractive) and **do not** correspond to 53.29.
- Reading: every selector is about 10 points below the oracle, far more than the human–utility gap at any temperature (at most 1.6). **The main bottleneck is picking the right evidence, not the choice between the two kinds of supervision.**
- Sources: `outputs/c/oracle-adapted-dev/{metrics_oracle_dev.json,scores_oracle_dev.jsonl,run.json}`; check scripts `scripts/verify_tables.py` (output `data/verify.json`) and `scripts/verify_temperature_run.py` (field `oracle793`). Intervals in this table come from these two scripts (one bootstrap implementation), not the `human_vs_utility.json` implementation of Table 1.

---

## Table 4 · Dev checks of three limitations (QLoRA-Qwen, 1,005 questions, 2026-11-30)

Uses existing dev per-question files only: no new generation and no test data. Intervals as in the main results (paper-clustered paired bootstrap, 4,000 resamples, seed 20261116), computed by `scripts/limitations_analysis.py` with output in `data/limitations_dev.json`. Paper iteration order differs from `human_vs_utility.json`, so overall-contrast endpoints differ by about ±0.02; the main text still cites `human_vs_utility.json`.

### 4a · Does unmatched evidence length explain the utility–human difference?

Mean evidence tokens: BM25 399, human 415, utility τ=0.1 / 0.3 / 1.0 = 447 / 449 / 457.

| utility − human (Answer F1) | Identical selections | Different, utility evidence **not longer** | Utility evidence **longer** | Spearman of per-question token diff vs. F1 diff |
|---|---|---|---|---|
| τ=0.1 | 484 q, 0.00 | 139 q, +2.51 [−1.27, 6.48] | 382 q, 0.00 [−2.33, 2.41] | −0.02 (521 q) |
| τ=0.3 | 463 q, 0.00 | 157 q, +0.46 [−3.26, 4.24] | 385 q, −2.16 [−4.81, 0.55] | −0.05 |
| τ=1.0 | 416 q, 0.00 | 162 q, −2.61 [−7.03, 1.76] | 427 q, −2.53 [−4.94, −0.07] | +0.02 |

**Conclusion: longer evidence is not where utility's score comes from.**
- τ=0.1 ties human exactly (0.00) where its evidence is longer; its small lead is on questions where its evidence is not longer.
- Per-question token and score differences are almost uncorrelated.
- τ=1.0 trails by about 2.5 in both groups, so its deficit is not about length either.

Identical selections give exactly 0 difference, confirming generation is deterministic.

### 4b · The 128-token output cap

Dropping the 36 questions where **any** of the 7 compared conditions (full4k, full16k, BM25, human, three utility) hit the cap, and recomputing on the remaining 969:

| Contrast | All 1,005 | 969 after dropping 36 |
|---|---|---|
| utility τ=0.1 − human | +0.35 [−0.66, 1.37] | +0.46 [−0.56, 1.55] |
| utility τ=0.3 − human | −0.76 [−1.89, 0.41] | −0.68 [−1.84, 0.55] |
| utility τ=1.0 − human | −1.50 [−2.75, −0.21] | −1.29 [−2.54, **+0.01**] |
| human − BM25 | +8.32 [6.13, 10.56] | +8.54 [6.28, 10.69] |
| full16k − full4k | +3.66 [2.23, 5.05] | +3.56 [2.18, 4.99] |
| full16k − human | +1.97 [−0.15, 4.04] | +2.04 [−0.19, 4.28] |

**Conclusion: the cap changes no conclusion's direction.** The only note is that human's advantage at τ=1.0 has an upper endpoint of +0.01 after dropping capped questions, so that advantage was borderline to begin with.

### 4c · Does independent per-paragraph scoring miss complementary evidence?

Grouped by the number of evidence passages of the first eligible reference:

| Evidence passages | n | human | τ=0.1 | τ=0.3 | τ=1.0 | τ=0.1 − human | Human-evidence Recall@3: human / τ=0.1 |
|---|---:|---:|---:|---:|---:|---|---|
| 1 | 616 | 51.49 | 52.25 | 51.35 | 49.98 | +0.76 [−0.66, 2.11] | 68.5 / 66.2 |
| 2 | 168 | 42.05 | 40.35 | 39.50 | 39.43 | −1.70 [−4.10, 0.71] | 44.9 / 42.6 |
| 3+ | 117 | 32.76 | 33.98 | 31.50 | 30.62 | +1.22 [−1.94, 4.82] | 29.1 / 24.4 |
| No eligible evidence | 104 | 37.48 | 37.74 | 36.55 | 38.65 | +0.25 [−2.66, 3.13] | — |

Pooling the 285 questions with ≥2 passages:
- τ=0.1 − human = −0.50 [−2.35, 1.34], not significant;
- τ=0.3 = −2.02 [−4.08, −0.07] and τ=1.0 = −2.42 [−4.70, −0.23], both significantly behind.

Redundancy among the three passages (mean pairwise word-set Jaccard): human 0.146, τ=0.1 0.150, τ=1.0 0.154, BM25 0.136. Share of questions whose three passages include adjacent paragraphs: human 34.4%, τ=0.1 37.3%.

**Conclusion: independent scoring has a cost, but it is not significant at a good temperature.**
- When several passages are needed, utility recovers less human evidence (4.6 points lower Recall@3 on 3+ passage questions); τ=0.3 and τ=1.0 fall significantly behind on multi-passage questions.
- τ=0.1's gap on multi-passage questions is not significant.
- Utility's three passages are only slightly more redundant than human's.

This is direct evidence that independent utility scoring can ignore complementarity, but its effect on the final version (τ=0.1) is limited.

## Table 5 · Dev robustness retrains of τ=0.1 (QLoRA-Qwen, 1,005 questions, 2026-12-10)

Run after the single test run; test was not touched. One training seed each, same trainer settings and frozen generator.

| Run | What changes | Answer F1 | Evidence F1 | vs. A control | vs. human |
|---|---|---:|---:|---|---|
| A control | identical retrain (training noise) | 46.29 | 33.35 | — | +0.00 [−0.99, 1.03] |
| B same subsets | utility trains on the human selector's candidate subsets | 45.60 | 33.30 | −0.69 [−1.52, 0.13] | −0.68 [−1.71, 0.35] |
| C multi-reference | targets averaged over all eligible references (60 training questions change) | 46.25 | 33.32 | −0.04 [−0.33, 0.26] | −0.04 [−1.02, 0.97] |

Neither the candidate-sampling difference nor using only the first reference moves dev Answer F1 beyond retraining noise (A vs. original τ=0.1: −0.34 [−1.01, 0.31]).
Scripts: [`scripts/robustness/`](../scripts/robustness/README.md) · data: `reports/data/robustness/`.
