# Whose Evidence Helps? Human- vs. Generator-Supervised Evidence Selection on QASPER

10-423/623/723 Generative AI course project (Fall 2026): Yudi Guo, Lanfang Hai, Rody Xie.

We hold one generator fixed (Qwen2.5-7B-Instruct + one frozen QLoRA adapter) and change only the
evidence it sees. Two copies of one MiniLM cross-encoder are trained with the same script; they differ
only in their target: human evidence labels, or the generator's own utility (per-token gain in the
log-probability of the gold answer when a paragraph is added). The held-out test set was run once
under a frozen protocol (`test_freeze/`).

This `main` branch merges the three working branches: `yudi/data-selector`, `rody/bm25` and `lanf`.

## Where things are

| Part | Author | Files |
|---|---|---|
| Candidate pool, evidence mapping, eligibility | Yudi | `code/data_prep.py`, `code/prep_split_only.py` |
| Human targets, shared selector trainer, prediction | Yudi | `code/make_targets_human.py`, `code/train_selector.py`, `code/predict_selector.py`, `code/eval_selection.py` |
| RQ1 / selector / training-label analyses, figures, RQ3 sheet | Yudi | `code/analysis_*.py`, `code/make_figures.py`, `code/make_rq3_sheet.py`, `outputs/analysis/` |
| BM25 baseline | Rody | `code/select_bm25.py` |
| Utility scoring (executed bf16 version) and temperature runs | Rody | `code/provenance/score_utility_bf16_checked.py`, `code/score_utility.py`, `code/run_*.py`, `code/validate_utility.py`, `UTILITY_HANDOFF.md` |
| Prompt, generation, evaluation, QLoRA training | Lanfang | `code/c_*.py`, `code/tests/`, `reports/qlora.md` |
| Frozen test protocol and verification | Lanfang | `test_freeze/` |
| Result summaries | Lanfang | `reports/results.md` (dev), `reports/test_results.md` (test), `reports/rq3/` |
| Unmodified official evaluator | AllenAI | `code/third_party/qasper_evaluator.py` |

Per-member setup and pipeline details: `code/README.md` (data and selectors), `README_C.md`
(generator and evaluation), `UTILITY_HANDOFF.md` (utility scoring).

## Data

QASPER v0.3 is not redistributed here except for processed train files used by the generator code.
Download the official train/dev and test tarballs from AllenAI into `data/raw/`, then run
`python code/data_prep.py`. Test-split predictions and rankings are not committed.
