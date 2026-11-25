# Utility selector handoff — 2026-11-25

Completed: full QLoRA utility scoring on 2,172 eligible train questions, utility targets at temperature 1.0, two-epoch MiniLM selector training, and top-10 rankings for all 1,005 dev questions. No test split was used.

## File for C / Lanfang

`outputs/selectors/utility/selections_utility_dev.jsonl`

Use `ranked_ids[:3]`, then put the selected evidence in document order for the frozen generator. This file contains top-10 rankings, not generated answers. Utility Answer F1 remains pending C's generation/evaluation. Yudi can use the same file for human-versus-utility analysis.

## Results and validation

- Raw rows: 2,172; all question/reference IDs, candidate coverage, finite scores and utility formulas validated.
- Targets: 2,172; checked against softmax of saved utilities at temperature 1.0.
- Dev rows: 1,005; unique full question coverage, valid candidate IDs, top-10 lengths and descending finite scores validated.
- Dev top-3 Evidence F1 (all): **32.12**; answerable: **34.16**; eligible evidence recall@3: **61.36**. This is evidence evaluation, not Answer F1.
- Mean train KL: epoch 0 **0.7347954363**, epoch 1 **0.3183437379**. Loss is not a dev accuracy measure.

## Generator and numerical provenance

- Base: `Qwen/Qwen2.5-7B-Instruct`, revision `a09a35458c702b33eeacc393d103063234e8bc28`.
- Frozen C adapter: `outputs/c/qlora-train-3/adapter` from `lanf`. Adapter weights SHA-256: `a1f71e188effd0e211226f232c1a7dc7b6eb6bb960bb028a6be0d2f593048715`; config: `3aabd12395923726912cbb124725b0254d3dbc8e171d7a42dada5d4231528ac6`.
- Prompt: `code/c_prompt.py`, c-draft-v1, SHA-256 `f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17`.
- **FP16**, no quantization, batch size 2, seed 13. First **376** questions on Colab T4 with CPU/disk offload and torch `2.14.1+cu130`; remaining **1,796** on Runpod A100 SXM4 80GB, fully GPU resident, torch `2.8.0+cu129`.
- Original manifest is intentionally preserved; migration JSON records destination settings and the hash of the preserved prefix. Both executed scoring source hashes and the exact 376-row prefix were verified locally against the uploaded archive.
- **Deviation from C's requested BF16:** these labels use FP16. Do not describe the generator precision/hardware as an unchanged controlled BF16 setup. Cross-device/precision agreement has not been measured; disclose this limitation in reporting.
- Summary mean/estimated hours mix historical T4 and A100 rows; the reported A100 device does not mean every row was scored there.

## Selector settings

Unchanged `code/train_selector.py` defaults: `cross-encoder/ms-marco-MiniLM-L-6-v2`, max_len 256, epochs 2, lr 2e-5, warmup 0.1, grad_accum 4, max_cands 64, section prefixes enabled, save_top 10, seed 13. Exact executed arguments and training log are in the result directory; absolute `/workspace` paths describe the original machine.

## Artifacts

The result directory includes raw scores, targets, summaries, manifests/migration audit, selector config/log, evidence evaluation, temperature decision, and checksums. Full original `utility_results.zip`, including the trained selector weights/tokenizer and console log, is attached to the GitHub Release `utility-qlora-fp16-2026-11-25`. It is kept out of Git history to avoid a 91 MB model binary in every clone.

## Reproduce

Install `code/requirements_utility.txt` without replacing the platform CUDA PyTorch. Prepare processed train/dev data with the existing pipeline, and obtain the frozen C adapter from `lanf`. The repo's scoring source is byte-identical to the executed A100 version; the executed T4 version is preserved at `code/provenance/score_utility_t4.py` (run it in place of `code/score_utility.py` if reproducing that old stage).

```bash
PYTHONPATH=code python code/validate_utility.py raw outputs/selectors/utility/qlora_train_raw.jsonl
PYTHONPATH=code python code/score_utility.py --raw-input outputs/selectors/utility/qlora_train_raw.jsonl --temperature 1.0 --targets-output /tmp/targets_utility_train.jsonl
python code/train_selector.py --targets /tmp/targets_utility_train.jsonl --name utility --out_dir /tmp/utility_reproduction
PYTHONPATH=code python code/validate_utility.py selections /tmp/utility_reproduction/utility/selections_utility_dev.jsonl
```

For fresh A100 scoring, use `--gpu-fp16 --sample 0 --batch-size 2 --seed 13` with the frozen model/revision/prompt/adapter. For a T4-to-A100 migration, use `--resume --migrate-resume` and retain the original manifest. Never remove migration audit files to bypass validation.
