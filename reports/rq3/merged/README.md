# RQ3 · merged labels (74 dev questions; A = human, B = utility τ=0.1)

Inputs:
- `rq3_yudi_final.csv`: yudi/data-selector `af1707e`.
- `rq3_rody_final.csv`: rody/bm25 `fdcf534`.
- `rq3_lanfang_final.csv`: lanf `9f93ff0`.

Script: `scripts/merge_rq3.py` (from the repo root: `python3 -I scripts/merge_rq3.py reports/rq3 reports/rq3/merged`; Yudi's and Rody's files are copied into `reports/rq3/` from the commits above. It also reads `data/processed/questions_dev.jsonl` from Yudi's preprocessing, which is not committed on this branch.) Outputs: `rq3_merged.csv` (every item, with the added columns below) and `rq3_merged_summary.json`.

## Rule applied at merge time

**The three annotators' raw labels are not changed.** The merge applies one rule, decided from **all** of each question's references in `questions_dev.jsonl`, not from the `reason` column:

- **All references Unanswerable** (5 items: 44, 48, 59, 63, 74):
  - There is no evidence for passages to be sufficient for, so sufficiency is recorded as `N/A` and these items are left out of the sufficiency comparison.
  - They are reported separately by whether each side abstained.
  - This settles the Rody/Lanfang difference: Rody labeled items 44, 59 and 74 `neither`, and Lanfang labeled item 63 `both`, although in all four both sides correctly abstained.
- **Mixed references** (some Unanswerable, some not; 6 items: 2, 9, 31, 41, 49, 64) **stay in** the sufficiency analysis.
  - Example: Yudi's item 49 has references No and Unanswerable, and its `reason` is `unanswerable`. It still counts toward sufficiency.

Added columns: `reference_types`, `all_references_unanswerable`, `mixed_unanswerable_reference`, `sufficient_for_analysis`, `abstained_human` / `abstained_utility` (filled only for the 5 all-Unanswerable items), `answer_f1_human`, `answer_f1_utility_tau0.1`.

## Results

**Unanswerable items (n=5).** human abstained on 4/5 and utility on 4/5. Both failed only on item 48, where each gave a specific answer with no support (MN / frozen embeddings).

**Evidence sufficiency (n=69).**

| sufficient | Items |
|---|---:|
| both | 30 |
| neither | 29 |
| B only (utility) | 6 |
| A only (human) | 4 |

- human's top-3 is sufficient on 34/69 (49.3%); utility's on 36/69 (52.2%).
- Of the 10 items where only one side is sufficient, utility has 6 and human 4. The sample is small, so we make no significance claim; read this as a direction only.
- 29 items (42%) are sufficient on neither side, which agrees with the dev oracle gap (gold evidence 53.29 vs. about 43 for either selector): the main bottleneck is getting the right evidence into the top 3.

| Do the side-only passages help? | yes | partly | no |
|---|---:|---:|---:|
| B only (utility) | 18 | 19 | 32 |
| A only (human) | 12 | 14 | 43 |

**Main reasons for disagreement (n=69).**

| reason | Items |
|---|---:|
| other | 30 |
| caption-or-table | 16 |
| missing-context | 10 |
| gold-incomplete | 5 |
| redundant | 4 |
| distractor | 3 |
| unanswerable | 1 |

The single `unanswerable` is Yudi's item 49, a mixed-reference item; the raw label is kept.

## Caveats

- Every item was labeled by one person only; there is no double labeling, so inter-annotator agreement cannot be computed. The annotators' distributions differ: Yudi has more `both`, Lanfang more `neither`, and only Rody used `redundant`. Because each person had different items, this mixes item differences with differences in labeling standards.
- `other` is the largest reason category (30/69); its contents are explained case by case in `notes`.
- All labels started as AI (Claude) drafts and were then reviewed and confirmed by each annotator; the drafts are kept in the per-person `*_ai_draft.csv` files.
- The 74 items are every dev question where the τ=0.1 and human top-3 share at most one passage (8 share none, 66 share one). They are the full set of strong disagreements, not a random sample, so the proportions above do not generalize to the whole dev set.
