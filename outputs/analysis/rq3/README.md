# RQ3 · Evidence overlap and answer quality

![Evidence F1 versus Answer F1 on the QASPER development set](rq3_evidence_vs_answer.png)

Each panel covers the same 1,005 QASPER development questions with three selected passages and the same frozen Qwen2.5-7B QLoRA generator. Color and fill indicate whether the reference evidence cites a figure or table. Marks are grouped at the original score coordinates within each category. Larger marks indicate more questions at those coordinates.

[Source score data](https://github.com/RodyXie/generative-ai-project/blob/6026762963069719a3af5a61767b2ff61f64bfec/midway/C_%E4%BA%A4%E4%BB%98_2026-11-27/rq3/scatter_evidence_vs_answer_k3.csv)

```sh
python plot_rq3_scatter.py scatter_evidence_vs_answer_k3.csv rq3_evidence_vs_answer.png
```

## Report text

**Selector methods.** We ranked paragraphs and figure or table captions within each source paper. BM25 used lowercased alphanumeric tokens, default BM25Okapi parameters, and original candidate order to break ties. For utility supervision, we scored the first eligible reference answer with each passage and with no evidence using the frozen QLoRA generator. Utility was the passage's gain in teacher-forced log probability per answer token. We applied a temperature-scaled softmax to the passage utilities and trained the same MiniLM cross-encoder used for human supervision, with the corresponding target distribution. At evaluation, the generator received each selector's three highest-ranked passages in document order.

**Development results.** Across the 1,005 development questions, BM25 reached 17.44 Evidence F1@3. Human supervision reached 35.33 Evidence F1@3 and 46.28 Answer F1. Utility at τ = 0.1 reached 33.53 Evidence F1@3 and 46.63 Answer F1. The paired answer-score difference was +0.35 points (95% CI −0.64 to +1.35). The τ = 0.3 and τ = 1.0 runs reached 45.53 and 44.79 Answer F1, respectively. The retrospective training-only KL rule favored τ = 0.3. We selected τ = 0.1 on development Answer F1 and froze it for the held-out comparison, so its development advantage may be optimistic. The scatter plots show that some answers scored well even when the retrieved passages had zero overlap with the reference evidence, and some answers scored poorly despite high overlap. These examples motivate checking evidence sufficiency at the passage level.

[Three-temperature results](../../selectors/utility_temperatures/README.md) · [Frozen test protocol](https://github.com/RodyXie/generative-ai-project/commit/e404dcc)

## Annotation review

[rq3_rody_ai_draft.csv](rq3_rody_ai_draft.csv) contains AI-proposed labels and passage-level rationales for the 25 cases assigned to Rody. A denotes the human-supervised selector and B denotes the τ = 0.1 utility selector. The reason column follows the categories in the team's draft rubric. Notes flag reference disagreements and passages that may explain an answer difference. The `annotator` column preserves the assignment from the team sheet. The `label_source` column records who generated the draft and its review status. The draft is retained for provenance. [rq3_rody_final.csv](rq3_rody_final.csv) contains the 25 rows Rody reviewed and confirmed, using the team sheet column names.

[Team annotation cards and blank labels](https://github.com/RodyXie/generative-ai-project/tree/6026762963069719a3af5a61767b2ff61f64bfec/midway/C_%E4%BA%A4%E4%BB%98_2026-11-27/rq3/sheet_tau0p1_n74)
