# QASPER evidence-selection code

All commands run from the project root (the folder that contains `code/` and `data/`).

## Setup

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -r code/requirements.txt
```

Raw data goes in `data/raw/` (extract both official tarballs there).
`code/third_party/qasper_evaluator.py` is the unmodified official evaluator.

## Pipeline (member A's part)

| Step | Command | Output (in `data/processed/`) |
|---|---|---|
| 1. Candidate pool + questions | `.venv/bin/python code/data_prep.py` | `candidates_<split>.jsonl`, `questions_<split>.jsonl`, `prep_stats.json` |
| 2. Human targets | `.venv/bin/python code/make_targets_human.py --split train` | `targets_human_train.jsonl` |
| 3. Train a selector | `.venv/bin/python code/train_selector.py --targets data/processed/targets_human_train.jsonl --name human` | `outputs/selectors/human/` (model + `selections_human_dev.jsonl`) |
| 4. Evaluate selections | `.venv/bin/python code/eval_selection.py --selections outputs/selectors/human/selections_human_dev.jsonl --k 3` | printed JSON |

The **utility selector uses the same `train_selector.py`**, only with
`--targets data/processed/targets_utility_train.jsonl --name utility`. Do not change any
other flag between the two runs; that is what keeps the comparison controlled.

## File formats (shared by all members)

**`candidates_<split>.jsonl`**: one line per paper
```json
{"paper_id": "1909.00694", "title": "...", "abstract": "...",
 "candidates": [{"id": "1909.00694::p0", "type": "paragraph", "section": "Introduction",
                 "section_idx": 0, "order": 0, "position": 0.0, "text": "...", "eval_string": "..."},
                {"id": "1909.00694::c0", "type": "caption", "file": "1-Figure1-1.png", "text": "Figure 1: ...",
                 "eval_string": "FLOAT SELECTED: Figure 1: ..."}]}
```
- Paragraphs in document order, then figure/table captions. Empty and duplicate texts are dropped.
- `eval_string` is the exact string the official evaluator compares. Put it in `predicted_evidence`.
- `position` is the paragraph's relative position in the paper (0 = start, 1 = end); `null` for captions.

**`questions_<split>.jsonl`**: one line per question
```json
{"question_id": "...", "paper_id": "...", "question": "...", "has_float_evidence": false,
 "references": [{"answer": "...", "type": "extractive|abstractive|boolean|none",
                 "evidence": ["raw strings"], "evidence_ids": ["paper::p3"], "eligible": true}]}
```
- `answer` / `type` follow the official evaluator exactly.
- `eligible` = answerable, nonempty evidence, and every evidence string maps to a candidate.

**`targets_<name>_<split>.jsonl`**: selector training targets (human and utility use the same format)
```json
{"question_id": "...", "paper_id": "...", "targets": {"paper::p3": 0.5, "paper::p7": 0.5}}
```
Missing candidates have probability 0. Probabilities sum to 1.
During training each question uses at most 64 candidates (`--max_cands`): all nonzero-target
candidates plus random others. If a target has more than 64 nonzero entries (dense utility
softmax), only the 64 highest-target candidates are kept and renormalized.

**`selections_<method>_<split>.jsonl`**: output of any selector (BM25, human, utility, oracle)
```json
{"question_id": "...", "paper_id": "...", "method": "human", "ranked_ids": ["paper::p3", "..."], "scores": [4.1, "..."]}
```
Take `ranked_ids[:3]` for top-3. The generator should present them in document order.

## Data notes (from `prep_stats.json`)

- 96.5% of train evidence strings map to a candidate after whitespace normalization. The
  unmapped ones are almost all **section headings** (e.g. "Baselines and Approach"), not
  paragraphs; annotations containing them are not eligible for selector training.
- Eligible questions (have >= 1 eligible annotation): train 2,172 / 2,593, dev 901 / 1,005.
- Gold evidence with gold-evidence ids gives dev Evidence F1 = 96.0 with the official
  evaluator (checked by running the official script). It is below 100 because some gold
  strings differ from the paper text by whitespace and some questions have no eligible reference.
- Figure/table images are not used; captions only.
