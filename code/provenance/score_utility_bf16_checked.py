"""Score QASPER train candidates with a frozen Qwen model via teacher forcing.

Use --prompt-module c_prompt once C's module is available on the Python path.
The module can expose C's messages_for(question, evidence_text) or an adapter
build_messages(question, evidence_list). Empty evidence represents the baseline.
"""

import argparse
import hashlib
import importlib
import inspect
import json
import math
import os
import random
import statistics
import sys
import time
from pathlib import Path

import torch

from common import DATA_DIR, candidate_text, load_candidates, load_questions, read_jsonl


def load_prompt(module_name):
    module = importlib.import_module(module_name)
    if hasattr(module, "build_messages"):
        return module, module.build_messages

    def build_messages(question, evidence):
        return module.messages_for(question, "\n\n".join(evidence))

    return module, build_messages


def training_examples(questions, human_targets):
    examples = [
        (question, reference)
        for question in questions
        if (reference := next((r for r in question["references"] if r["eligible"]), None))
        is not None
    ]
    expected = {(q["question_id"], q["paper_id"]) for q, _ in examples}
    actual = {(row["question_id"], row["paper_id"]) for row in human_targets}
    if expected != actual or len(actual) != len(human_targets) or len(expected) != len(examples):
        raise ValueError("Eligible questions do not exactly match the human training targets")
    return examples


def score_batch(model, pad_id, prompts, answer_ids):
    """Return answer-only log likelihoods. Left padding aligns answer tokens."""
    length = max(map(len, prompts)) + len(answer_ids)
    inputs = []
    masks = []
    for prompt in prompts:
        padding = length - len(prompt) - len(answer_ids)
        inputs.append([pad_id] * padding + prompt + answer_ids)
        masks.append([0] * padding + [1] * (length - padding))
    device = model.device
    input_ids = torch.tensor(inputs, device=device)
    mask = torch.tensor(masks, device=device)
    positions = (mask.cumsum(dim=-1) - 1).clamp_min(0)
    n_answer = len(answer_ids)
    scoring_model = model.get_base_model() if hasattr(model, "get_base_model") else model
    parameters = inspect.signature(scoring_model.forward).parameters
    keep = {}
    if "logits_to_keep" in parameters:
        keep["logits_to_keep"] = n_answer + 1
    elif "num_logits_to_keep" in parameters:
        keep["num_logits_to_keep"] = n_answer + 1
    with torch.inference_mode():
        logits = model(input_ids=input_ids, attention_mask=mask, position_ids=positions,
                       use_cache=False, **keep).logits[:, -n_answer-1:-1].float()
        log_probs = logits.log_softmax(dim=-1)
        return log_probs.gather(-1, input_ids[:, -n_answer:].unsqueeze(-1)).sum(dim=1).flatten().tolist()


def score_question(model, tokenizer, build_messages, question, reference, candidates, batch_size):
    question_text = question["question"]
    answer = reference["answer"]
    answer_ids = tokenizer.encode(answer, add_special_tokens=False)
    if not answer_ids:
        raise ValueError(f"Empty tokenized answer for {question['question_id']}")

    def prompt_ids(evidence):
        messages = build_messages(question_text, evidence)
        rendered = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        if not ids:
            raise ValueError(f"Empty tokenized prompt for {question['question_id']}")
        combined = tokenizer.encode(rendered + answer, add_special_tokens=False)
        if combined != ids + answer_ids:
            raise ValueError(f"Answer token boundary changed for {question['question_id']}")
        return ids

    start = time.perf_counter()
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    baseline, = score_batch(model, pad_id, [prompt_ids([])], answer_ids)
    scores = []
    for offset in range(0, len(candidates), batch_size):
        batch = candidates[offset:offset + batch_size]
        prompts = [prompt_ids([candidate_text(candidate)]) for candidate in batch]
        scores.extend(score_batch(model, pad_id, prompts, answer_ids))
    if not scores or not all(math.isfinite(score) for score in [baseline, *scores]):
        raise ValueError(f"Missing or non-finite scores for {question['question_id']}")
    return {
        "question_id": question["question_id"],
        "paper_id": question["paper_id"],
        "annotation_id": reference["annotation_id"],
        "answer_tokens": len(answer_ids),
        "baseline_log_prob": baseline,
        "gold_ids": reference["evidence_ids"],
        "with_evidence_log_probs": dict(zip((c["id"] for c in candidates), scores)),
        "utility": {c["id"]: (score - baseline) / len(answer_ids)
                    for c, score in zip(candidates, scores)},
        "elapsed_seconds": time.perf_counter() - start,
    }


def distribution(utility, temperature):
    maximum = max(utility.values())
    weights = {cid: math.exp((score - maximum) / temperature) for cid, score in utility.items()}
    total = sum(weights.values())
    return {cid: weight / total for cid, weight in weights.items()}


def write_targets(path, rows, temperature):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as targets:
        for row in rows:
            target = {"question_id": row["question_id"], "paper_id": row["paper_id"],
                      "targets": distribution(row["utility"], temperature)}
            targets.write(json.dumps(target, allow_nan=False) + "\n")


def summarize(rows):
    hit = []
    gold_ranks = []
    for row in rows:
        order = sorted(row["utility"], key=row["utility"].get, reverse=True)
        ranks = {candidate_id: i for i, candidate_id in enumerate(order, start=1)}
        gold_ranks.extend(ranks[candidate_id] for candidate_id in row["gold_ids"])
        hit.append(bool(set(order[:3]) & set(row["gold_ids"])))

    temperatures = {}
    for temperature in (0.1, 0.3, 1.0):
        probabilities = [distribution(row["utility"], temperature) for row in rows]
        temperatures[temperature] = {
            "mean_entropy_nats": statistics.mean(
                -sum(p * math.log(p) for p in values.values() if p)
                for values in probabilities
            ),
            "mean_top3_mass": statistics.mean(
                sum(sorted(values.values(), reverse=True)[:3]) for values in probabilities
            ),
        }
    seconds = [row["elapsed_seconds"] for row in rows]
    return {
        "questions": len(rows),
        "mean_gold_rank": statistics.mean(gold_ranks),
        "top3_gold_hit_rate": statistics.mean(hit),
        "mean_seconds_per_question": statistics.mean(seconds),
        "median_seconds_per_question": statistics.median(seconds),
        "temperatures": temperatures,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt-module")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--revision")
    parser.add_argument("--adapter", type=Path, help="Frozen PEFT adapter for final utility labels")
    parser.add_argument("--local-offload", action="store_true", help="Original BF16 weights, streamed from disk to Apple GPU")
    parser.add_argument("--resident-gib", type=float, default=5.0)
    parser.add_argument("--t4-offload", action="store_true", help="FP16 on CUDA, with CPU weight offload for a 16GB GPU")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--sample", type=int, default=100, help="Use 0 for all eligible questions")
    parser.add_argument("--seed", type=int, default=13)
    raw_files = parser.add_mutually_exclusive_group(required=True)
    raw_files.add_argument("--raw-output", type=Path)
    raw_files.add_argument("--raw-input", type=Path, help="Reuse stored scores to write targets")
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--targets-output", type=Path)
    parser.add_argument("--progress-every", type=int, default=0)
    parser.add_argument("--resume", action="store_true", help="Append to a verified matching raw run")
    parser.add_argument("--gpu-fp16", action="store_true", help="FP16 fully resident on CUDA")
    parser.add_argument("--migrate-resume", action="store_true", help="Audit hardware migration while retaining original manifest")
    args = parser.parse_args()
    if args.gpu_fp16 and (args.t4_offload or args.local_offload):
        parser.error("Choose only one loading profile")
    if args.migrate_resume and not args.resume:
        parser.error("Migration requires resume")
    if args.batch_size < 1 or args.sample < 0:
        parser.error("batch size must be positive and sample must be nonnegative")
    if args.local_offload and (not args.adapter or not math.isfinite(args.resident_gib) or args.resident_gib <= 0):
        parser.error("Local offload requires the frozen adapter and a positive resident budget")
    if args.t4_offload and (args.local_offload or not args.adapter):
        parser.error("T4 offload requires the frozen adapter and cannot be combined with local offload")
    if args.targets_output and (
        args.temperature is None or not math.isfinite(args.temperature) or args.temperature <= 0
    ):
        parser.error("writing targets requires a finite, positive temperature")
    if args.raw_input and not args.targets_output:
        parser.error("--raw-input requires --targets-output and --temperature")
    if not args.raw_input and not args.prompt_module:
        parser.error("scoring requires --prompt-module")
    if args.resume and (args.raw_input or not args.raw_output.exists()):
        parser.error("--resume requires an existing --raw-output")
    if args.targets_output and args.raw_output:
        if args.targets_output.resolve() == args.raw_output.resolve():
            parser.error("raw and target outputs must have distinct paths")
    for path in (args.raw_output, args.targets_output):
        if path is not None and path.exists() and not (args.resume and path == args.raw_output):
            parser.error(f"output already exists: {path}")

    if args.raw_input:
        rows = read_jsonl(args.raw_input)
        if not rows:
            parser.error("raw input contains no scores")
        write_targets(args.targets_output, rows, args.temperature)
        return

    prompt_module, build_messages = load_prompt(args.prompt_module)
    adapter_hashes = {}
    if args.adapter:
        if args.revision != "a09a35458c702b33eeacc393d103063234e8bc28":
            parser.error("Final adapter requires the frozen base revision")
        if getattr(prompt_module, "PROMPT_SHA256", None) != "f2df78c04d878e9be7f319766a29f312a44845ddce9d1cf75a8aab5980ea4d17":
            parser.error("Final adapter requires C's frozen prompt")
        expected = {
            "adapter_model.safetensors": "a1f71e188effd0e211226f232c1a7dc7b6eb6bb960bb028a6be0d2f593048715",
            "adapter_config.json": "3aabd12395923726912cbb124725b0254d3dbc8e171d7a42dada5d4231528ac6",
        }
        for name, digest in expected.items():
            adapter_hashes[name] = hashlib.sha256((args.adapter / name).read_bytes()).hexdigest()
            if adapter_hashes[name] != digest:
                parser.error(f"Frozen adapter checksum mismatch: {name}")
        if args.local_offload:
            if not torch.backends.mps.is_available():
                parser.error("Local offload requires an accessible Apple GPU")
            # Verify support rather than silently changing the experiment dtype.
            torch.ones(1, device="mps", dtype=torch.bfloat16)
        elif args.t4_offload or args.gpu_fp16:
            if not torch.cuda.is_available():
                parser.error("T4 offload requires CUDA")
        elif not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            parser.error("Final utility scoring requires CUDA with bfloat16 support")
    candidates = load_candidates("train", args.data_dir)
    examples = training_examples(
        load_questions("train", args.data_dir),
        read_jsonl(args.data_dir / "targets_human_train.jsonl"),
    )
    all_questions = len(examples)
    if args.sample:
        examples = random.Random(args.seed).sample(examples, args.sample)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if args.local_offload:
        device, dtype = "mps", torch.bfloat16
        torch.mps.set_per_process_memory_fraction(0.65)
    elif args.t4_offload or args.gpu_fp16:
        device, dtype = "cuda", torch.float16
    elif torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    else:
        device, dtype = "cpu", torch.float32
    assert device == "cuda" and dtype == torch.bfloat16, "STOP: actual scoring dtype is not BF16"
    print("CONFIRMED SCORING DTYPE:", dtype, "DEVICE:", torch.cuda.get_device_name(), flush=True)
    model_path = args.model
    if args.local_offload:
        from huggingface_hub import snapshot_download
        model_path = snapshot_download(args.model, revision=args.revision, cache_dir="models/hf-cache",
                                       allow_patterns=["*.json", "*.safetensors", "*.jinja", "merges.txt"])
    tokenizer = AutoTokenizer.from_pretrained(model_path, revision=args.revision,
                                             trust_remote_code=False)
    if args.local_offload:
        from local_model import load_streamed_model
        model = load_streamed_model(model_path, args.adapter, device, args.resident_gib)
    else:
        placement = {"device_map": {"": device}}
        if args.t4_offload:
            placement = {"device_map": "auto", "max_memory": {0: "9GiB", "cpu": "6GiB"},
                         "offload_folder": str(args.raw_output.parent / "offload"),
                         "low_cpu_mem_usage": True}
        model = AutoModelForCausalLM.from_pretrained(
            args.model, revision=args.revision, torch_dtype=dtype, **placement,
            use_safetensors=True, trust_remote_code=False,
        ).eval()
        if args.adapter:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, str(args.adapter), **placement).eval()
    metadata = {
        "model": args.model, "revision": args.revision,
        "adapter": str(args.adapter) if args.adapter else None,
        "adapter_sha256": adapter_hashes,
        "prompt_sha256": getattr(prompt_module, "PROMPT_SHA256", None),
        "dtype": str(dtype), "device": device, "seed": args.seed,
        "questions": len(examples), "batch_size": args.batch_size,
        "local_offload": getattr(model, "_local_offload_info", None),
        "torch_version": torch.__version__,
        "execution_profile": "cuda_fp16_resident" if args.gpu_fp16 else "t4_fp16_cpu_offload" if args.t4_offload else ("mps_bf16_disk_offload" if args.local_offload else "original"),
        "device_map": getattr(model, "hf_device_map", None),
        "local_loader_sha256": hashlib.sha256(Path(__file__).with_name("local_model.py").read_bytes()).hexdigest() if args.local_offload else None,
        "scoring_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "data_sha256": {name: hashlib.sha256((args.data_dir / name).read_bytes()).hexdigest()
                        for name in ("questions_train.jsonl", "candidates_train.jsonl", "targets_human_train.jsonl")},
    }
    rows = []
    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    manifest = args.raw_output.with_suffix(".manifest.json")
    if args.resume:
        previous = json.loads(manifest.read_text())
        if args.migrate_resume:
            invariant_keys = ("model", "revision", "adapter_sha256", "prompt_sha256", "dtype", "seed", "questions", "batch_size", "data_sha256")
            if not args.gpu_fp16 or previous.get("execution_profile") != "t4_fp16_cpu_offload":
                parser.error("Migration requires T4 FP16 source and resident FP16 destination")
            if any(previous.get(k) != metadata.get(k) for k in invariant_keys):
                parser.error("Migration rejected: scientific inputs or precision changed")
        elif previous != metadata:
            parser.error("Resume rejected: model, prompt, code, data or settings changed")
        rows = read_jsonl(args.raw_output)
        if len(rows) > len(examples):
            parser.error("Resume rejected: too many saved rows")
        for row, (question, reference) in zip(rows, examples):
            pool = {c["id"] for c in candidates[question["paper_id"]]}
            if (row["question_id"] != question["question_id"] or
                row["paper_id"] != question["paper_id"] or
                row["annotation_id"] != reference["annotation_id"] or
                set(row["utility"]) != pool or set(row["with_evidence_log_probs"]) != pool or
                row["answer_tokens"] <= 0 or
                not all(math.isfinite(v) for v in [row["baseline_log_prob"], *row["utility"].values(), *row["with_evidence_log_probs"].values()]) or
                not all(math.isclose(v, (row["with_evidence_log_probs"][cid] - row["baseline_log_prob"])/row["answer_tokens"], abs_tol=1e-7) for cid,v in row["utility"].items())):
                parser.error("Resume rejected: invalid saved row")
        with args.raw_output.open("rb") as saved:
            saved.seek(0, 2)
            if saved.tell():
                saved.seek(-1, 2)
                if saved.read(1) != b"\n":
                    parser.error("Resume rejected: incomplete final line; preserve and repair the file first")
        if args.migrate_resume:
            audit = {"source_manifest": previous, "destination": metadata,
                     "preserved_rows": len(rows), "raw_sha256_before": hashlib.sha256(args.raw_output.read_bytes()).hexdigest(),
                     "note": "FP16 retained; hardware and torch may differ. Cross-hardware numerical equivalence is not guaranteed."}
            audit_path = args.raw_output.with_suffix(".migration.json")
            if audit_path.exists():
                existing_audit = json.loads(audit_path.read_text())
                if existing_audit["destination"] != metadata or existing_audit["source_manifest"] != previous:
                    parser.error("Migration continuation settings differ from saved audit")
            else:
                audit_path.write_text(json.dumps(audit, indent=2))
        print(f"Resuming after {len(rows)} verified questions", flush=True)
    else:
        manifest.write_text(json.dumps(metadata, indent=2))
    done = len(rows)
    with args.raw_output.open("a" if args.resume else "x", buffering=1) as raw:
        for i, (question, reference) in enumerate(examples, start=1):
            if i <= done:
                continue
            row = score_question(model, tokenizer, build_messages, question, reference,
                                 candidates[question["paper_id"]], args.batch_size)
            raw.write(json.dumps(row, allow_nan=False) + "\n")
            raw.flush()
            os.fsync(raw.fileno())
            rows.append(row)
            if device == "mps":
                torch.mps.empty_cache()
            if args.progress_every and (i == 1 or i % args.progress_every == 0):
                print(f"Scored {i}/{len(examples)} questions", flush=True, file=sys.stderr)
    report = summarize(rows)
    report["estimated_full_hours"] = report["mean_seconds_per_question"] * all_questions / 3600
    report["device"] = torch.cuda.get_device_name() if device == "cuda" else device
    report["model"] = args.model
    report["adapter_sha256"] = adapter_hashes
    report["revision"] = getattr(model.config, "_commit_hash", None) or args.revision
    report["prompt_module"] = args.prompt_module
    report["prompt_sha256"] = getattr(prompt_module, "PROMPT_SHA256", None)
    report["chat_template_sha256"] = hashlib.sha256(tokenizer.chat_template.encode()).hexdigest()
    report["seed"] = args.seed
    report["dtype"] = str(dtype)
    if device == "cuda":
        report["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
    if args.targets_output:
        write_targets(args.targets_output, rows, args.temperature)
    print(json.dumps(report, indent=2))
    args.raw_output.with_suffix(".summary.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
