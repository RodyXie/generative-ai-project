# RQ3 · Dev questions where the two selectors disagree

We compared the human and utility (τ=0.1) top-3 on the 1,005 dev questions. All 74 questions where the two share at most one passage were labeled: 8 share none and 66 share one. On Answer F1, 39 tie, human is higher on 19 and utility on 16.

- [Labeling cards](sheet_tau0p1_n74/rq3_sheet.html) and the [blank label sheet](sheet_tau0p1_n74/rq3_labels.csv) use the same item numbers. Yudi, Rody and Lanfang labeled 25, 25 and 24 items, with no overlap.
- Final labels: [Yudi](rq3_yudi_final.csv), [Rody](rq3_rody_final.csv), [Lanfang](rq3_lanfang_final.csv) ([Lanfang's notes](README_lanfang.md)).
- [Merged labels and summary](merged/README.md), produced by [merge_rq3.py](../../scripts/merge_rq3.py).
- [Per-question candidate table](rq3_candidate_pool_k3.csv), [per-method scores](scatter_evidence_vs_answer_k3.csv), [alignment check](rq3_alignment_summary.json), [build script](../../scripts/build_rq3.py).

## Labeling rules

1. Read the question and all reference answers first, then both top-3 sets, then the two answers and their scores.
2. `sufficient`: can the question be answered correctly from the three given passages alone? If the answer is right but the needed information is not in the passages (the model answered from prior knowledge), mark neither and say so in notes.
3. `reason`: pick the single main one:
   - **caption-or-table**: the needed number is in a table or figure, but the candidate pool has only its caption;
   - **missing-context**: one side misses a key definition or setup paragraph;
   - **redundant**: one side's three passages repeat each other and crowd out complementary evidence (relevant to the concern that independent per-paragraph scoring ignores complementarity);
   - **gold-incomplete**: a non-gold passage answers the question equally well, so the human annotation is incomplete;
   - **distractor**: one side picked a related but misleading passage;
   - **unanswerable**: the question itself is unanswerable; the difference comes from whether the model abstains;
   - **other**.
4. If the two answers are identical or no cause is visible, record that rather than forcing a category.
