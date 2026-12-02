# RQ3 labels — Yudi Guo (items 1, 4, 7, …, 73; 25 questions)

Sheet: `lanf:reports/rq3/sheet_tau0p1_n74/` (A = human, B = utility τ=0.1). Development data only.

- `rq3_yudi_ai_draft.csv`: AI draft (Claude), kept for provenance.
- `rq3_yudi_final.csv`: reviewed and confirmed by Yudi on 2026-12-01. Change from review: item 4 a_only/b_only → partly. (Items 13, 22, 37, 43, 58, 61 were briefly relabeled redundant and reverted to other: under the README rule, redundant means one side's passages repeat each other and crowd out complementary evidence, which is not the case here.)

| Column | Counts |
|---|---|
| sufficient | both 15 · neither 9 · B 1 · A 0 |
| b_only_useful | yes 6 · partly 7 · no 12 |
| a_only_useful | yes 3 · partly 1 · no 21 |
| reason | other 11 · caption-or-table 7 · gold-incomplete 3 · distractor 2 · missing-context 1 · unanswerable 1 |

Observations from review:
1. Low top-3 overlap rarely means disagreement on the key passage: with overlap 1/3 the shared passage is often the gold passage that answers the question (37, 40, 43, 46, 58, 61), so both answers match.
2. "Neither" is mostly table questions: the answer is in table cells and at most the caption is in the pool (4, 31, 67, 73).
3. Correct yes/no answers can come from the generator's prior with no supporting passage (49, 52).
