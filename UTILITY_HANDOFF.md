# Utility selector final handoff — A100 BF16, 2026-11-25

**Use this BF16 run for the final experiment.** All 2,172 eligible train questions were freshly rescored on an A100-SXM4-80GB with BF16; no old FP16 rows were reused. The utility selector was retrained from the new labels, and all 1,005 dev rankings were validated. No test split was used.

## Three-temperature follow-up — completed 2026-11-26

**All three temperature selectors are now complete.** Use `outputs/selectors/utility_temperatures/{tau0p1,tau0p3,tau1p0}/selections_utility_dev.jsonl` for the comparison. Dev Evidence F1@3 is 33.53 / 32.65 / 31.95 respectively. All three Answer F1 results remain pending C's generation/evaluation. Full models, tokenizers and records are in Release `utility-three-temperatures-2026-11-26`.

The shared raw utility scores are the same full A100 BF16 run documented below. Training-only KL analysis suggested 0.3, but dev evidence metrics favor 0.1; these are different criteria. Report all three as a retrospective temperature comparison, without claiming a downstream QA winner. The original result directory below remains explicitly tau=1.0, not an overwritten or selected final temperature.

## File for Lanfang / C and Yudi

`outputs/selectors/utility/selections_utility_dev.jsonl`

It contains question_id, paper_id, method=utility, ranked_ids and scores, with top-10 candidates for every dev question. C should take ranked_ids[:3] and present evidence in document order with the frozen QLoRA generator. Utility Answer F1 remains pending C's generation/evaluation. Yudi can use these same final rankings for human-versus-utility analysis.

## Validated results

- Raw scores and targets: **2,172** questions, with exact eligible train coverage, valid references and candidate pools, finite scores and verified length-normalized utility formulas.
- Targets verified against saved utilities with **temperature 1.0**. The temperature was retained from the earlier fixed setting, not tuned on this dev result.
- Dev selections: **1,005**, complete unique coverage with valid top-10 IDs and descending finite scores.
- Top-3 dev Evidence F1 (all): **31.95**; answerable: **33.98**; eligible evidence recall@3: **61.07**. These are evidence metrics, not Answer F1.
- Mean train KL: epoch 0 **0.7293195552**, epoch 1 **0.3156689033**.

## Frozen generator and environment

- Base: Qwen/Qwen2.5-7B-Instruct, revision `a09a35458c702b33eeacc393d103063234e8bc28`.
- Adapter: `outputs/c/qlora-train-3/adapter`, from lanf. Weight SHA-256: `a1f71e188effd0e211226f232c1a7dc7b6eb6bb960bb028a6be0d2f593048715`; config SHA-256: `3aabd12395923726912cbb124725b0254d3dbc8e171d7a42dada5d4231528ac6`.
- Prompt: code/c_prompt.py, c-draft-v1; PROMPT_SHA256 `f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17`.
- Utility inference: **torch.bfloat16, CUDA, A100-SXM4-80GB, batch size 4, seed 13**, no quantization and no CPU/disk weight offload.
- PyTorch 2.8.0+cu129; provider PyTorch retained. Pinned direct dependencies in code/requirements_utility.txt.
- Utility uses the first eligible reference's original answer and answer-token log probability gain against empty evidence, divided by answer token count. No answer-type normalization or generation-F1 substitution.
- All archive checksums, executed scoring source hash, processed train data hashes, model/adapter/prompt settings, raw formulas, target distributions, selection coverage and evidence metrics were checked locally after downloading.

## Selector training

The unchanged shared trainer code/train_selector.py was used, with settings matched against Yudi's human config: cross-encoder/ms-marco-MiniLM-L-6-v2; max_len 256; epochs 2; lr 2e-5; warmup 0.1; grad_accum 4; max_cands 64; section prefixes enabled; save_top 10; seed 13. No train/dev limits. The BF16 requirement applies to Qwen utility scoring; selector training retains the shared human trainer's default precision.

## Files and reproduction

Raw scores, targets, BF16 manifest/summary, selector config/log, evidence evaluation, temperature decision and checksums are in this result directory. The original complete archive, including trained selector weights and tokenizer, is attached to GitHub Release **utility-qlora-bf16-2026-11-25**. checksums.json preserves the original archive-relative checksums; archive_checksums.json identifies the unmodified uploaded ZIP.

The exact executed BF16 scoring file is code/provenance/score_utility_bf16_checked.py. Its hash matches the run manifest. The executed runner is code/run_all_bf16_a100.py; it uses /workspace paths on Runpod, refuses existing BF16 output directories and asserts CUDA BF16 before loading the model. Obtain the frozen adapter from lanf, prepare the same train/dev data, and install code/requirements_utility.txt with a CUDA-enabled PyTorch >=2.6.

```bash
PYTHONPATH=code python code/validate_utility.py raw outputs/selectors/utility/qlora_train_raw.jsonl
PYTHONPATH=code python code/score_utility.py --raw-input outputs/selectors/utility/qlora_train_raw.jsonl --temperature 1.0 --targets-output /tmp/targets_utility_bf16_train.jsonl
python code/train_selector.py --targets /tmp/targets_utility_bf16_train.jsonl --name utility --out_dir /tmp/utility_bf16_reproduction
PYTHONPATH=code python code/validate_utility.py selections /tmp/utility_bf16_reproduction/utility/selections_utility_dev.jsonl
```
