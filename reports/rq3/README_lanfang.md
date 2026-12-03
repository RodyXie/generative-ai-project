# RQ3 labels — Lanfang Hai (items 3, 6, 9, …, 72; 24 questions)

Sheet: `reports/rq3/sheet_tau0p1_n74/` (A = human, B = utility τ=0.1). Development data only.

- `rq3_lanfang_ai_draft.csv`: AI draft (Claude), with `label_source` and `confidence` columns. Kept for provenance.
- `rq3_lanfang_final.csv`: reviewed by Lanfang on 2026-12-02. Uses the team sheet columns.

## Changes from review

**Label changes**

| Item | Change | Reason |
|---|---|---|
| 54 | a_only_useful no → **yes** | The A-only passage c2 states the full answer on its own. The card asks whether A-only passages contain useful content, so this counts even when the shared p23 already suffices. |
| 69 | sufficient neither → **B**; b_only_useful partly → **yes** | B-only p39 (NA model, human performance) and shared p34 (Word Count Baseline) cover the second reference. Both answers are "Yes" and score 0 because the format does not match the reference, not because the evidence is insufficient. |
| 9 | reason caption-or-table → **missing-context** | The caption text itself answers the question; no table cells are needed. B missed that caption. |
| 24 | b_only_useful no → **partly** | Same standard as item 6: qualitative support without numbers counts as partly. |
| 30 | b_only_useful no → **partly** | Same standard as item 6. |
| 72 | a_only_useful no → **partly** | Same standard as item 6. |

**Notes corrected; labels unchanged**

| Item | Correction |
|---|---|
| 15 | B also supports recall (p50), not just F-score. |
| 24 | Generated numbers (0.598, 0.675) are kept separate from the Answer F1 (17.4). |
| 45 | Wording changed to "no direct support in the selected passages" instead of asserting a model prior. |
| 57 | "Passage-level scoring split the list" is now given only as a possible explanation. |
| 66 | p57 is in A's top-3, not B's (the draft had this wrong). The deployed rule-based system is now separated from the modules the paper evaluates. |

**Calibration examples for evidence sufficiency**

Read the question and reference answers. Cover the generated answers and their scores while deciding whether each set of three passages supports a reference answer. Then inspect what the generator returned.

- [Item 3](sheet_tau0p1_n74/rq3_sheet.html#q3) — **B sufficient**. For evaluation on English, utility passage p8 reports F1 of 53.8 after training on Chinese and 44.1 after training on Chinese translated into English. The human selector retrieved three captions without those values. The utility-conditioned generator returned “Unanswerable.”
- [Item 18](sheet_tau0p1_n74/rq3_sheet.html#q18) — **both sufficient**. Both selectors retrieved p24, which reports F1 of 0.94 on Wikipedia and Twitter and 0.95 on Formspring. The human-conditioned output included both values (Answer F1 29.9). The utility-conditioned output was “Unanswerable” (0.0). The card shows the different outputs; the reason for abstention is unknown.

**Waiting on a team rule: items 48 and 63**
- The reference for both is Unanswerable. Item 48 is labeled neither (both sides guessed an answer); item 63 is labeled both (both sides abstained). The difference comes from the generator's output, not from the passages.
- Proposal:
  - keep reason=unanswerable;
  - record correct abstention separately (48: no/no, 63: yes/yes);
  - report unanswerable items apart from the others, with their own denominator, when comparing sufficiency rates;
  - re-check 48 and 63 under whatever rule the team adopts before merging A, B and C.

## Counts (final)

| Column | Counts |
|---|---|
| sufficient | neither 12 · both 6 · B 4 · A 2 |
| b_only_useful | no 15 · yes 5 · partly 4 |
| a_only_useful | no 13 · partly 8 · yes 3 |
| reason | other 13 · caption-or-table 5 · missing-context 3 · unanswerable 2 · distractor 1 |
