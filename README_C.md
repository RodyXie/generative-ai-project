# QASPER evidence selection and QA · generator and evaluation (Lanfang)

We compare two ways of supervising evidence selection. The human selector learns the annotated evidence; the utility selector learns which paragraphs raise the generator's probability of the reference answer. Each picks three passages, and the same frozen QLoRA-Qwen generator answers from them.

On the 1,451 held-out test questions, utility (τ=0.1) reaches 55.60 Answer F1 and human 54.00. The paper-clustered paired difference is +1.60, 95% interval [+0.57, +2.62]. Human has the higher Evidence F1 (38.76 vs. 37.44). τ was chosen on dev; the interval reflects paper sampling only, and each selector setting was trained with one seed.

## Results

- [Dev and test result tables](reports/results.md)
- [Test: six conditions, pre-registered contrasts and caveats](reports/test_results.md)
- [RQ3: disagreement cases, labeling rules and merged labels](reports/rq3/README.md)

## Reproduction and verification

- [QLoRA training, adapter and utility scoring](reports/qlora.md)
- [Test protocol and run steps](test_freeze/test_protocol.md) · [Machine-readable frozen settings and input hashes](test_freeze/freeze_protocol_test.json)
- [Ranking-input check](reports/data/test_check_rankings.json) · [Test-run verification](reports/data/test_verify_test_run.json)
- [Data preparation and selector code](code/README.md)
