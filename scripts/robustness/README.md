# Dev robustness retrains (2026-12-10)

Three dev-only retrains of the frozen tau=0.1 utility selector, run after the single test run. Test was not touched.
Each uses the same trainer settings as the original (`code/train_selector.py`, seed 13, 2 epochs, 64 candidates) and
the same frozen QLoRA generator, then is scored with the official evaluator on all 1,005 dev questions.

| Run | What changes | Script |
|---|---|---|
| A control | Nothing: identical retrain, measures training noise | `train_selector_variant.py` |
| B same subsets | Utility trains on the human selector's candidate subsets (gold + random fill to 64) instead of its own top-64 | `train_selector_variant.py --human-targets` |
| C multi-reference | Target = mean of softmax(u_j/0.1) over all eligible references (60 of 2,172 training questions change) | `score_extra_references.py`, `build_multiref_targets.py` |

Order of steps: `pipeline.sh`. Paired paper-cluster bootstrap (4,000 resamples, seed 20261116): `compare_variants.py`.

## Dev results (Answer-F1)

| Run | Answer-F1 | Evidence-F1 | vs. A control | vs. human (46.28) |
|---|---:|---:|---|---|
| original tau=0.1 | 46.63 | 33.53 | +0.34 [-0.31, 1.01] | +0.35 [-0.64, 1.35] |
| A control | 46.29 | 33.35 | — | +0.00 [-0.99, 1.03] |
| B same subsets | 45.60 | 33.30 | -0.69 [-1.52, 0.13] | -0.68 [-1.71, 0.35] |
| C multi-reference | 46.25 | 33.32 | -0.04 [-0.33, 0.26] | -0.04 [-1.02, 0.97] |

Neither change moves dev Answer-F1 beyond retraining noise. One training seed per run.
Outputs: `reports/data/robustness/`.
