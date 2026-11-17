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
    parameters = inspect.signature(model.forward).parameters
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
    args = parser.parse_args()
    if args.batch_size < 1 or args.sample < 0:
        parser.error("batch size must be positive and sample must be nonnegative")
    if args.targets_output and (
        args.temperature is None or not math.isfinite(args.temperature) or args.temperature <= 0
    ):
        parser.error("writing targets requires a finite, positive temperature")
    if args.raw_input and not args.targets_output:
        parser.error("--raw-input requires --targets-output and --temperature")
    if not args.raw_input and not args.prompt_module:
        parser.error("scoring requires --prompt-module")
    if args.targets_output and args.raw_output:
        if args.targets_output.resolve() == args.raw_output.resolve():
            parser.error("raw and target outputs must have distinct paths")
    for path in (args.raw_output, args.targets_output):
        if path is not None and path.exists():
            parser.error(f"output already exists: {path}")

    if args.raw_input:
        rows = read_jsonl(args.raw_input)
        if not rows:
            parser.error("raw input contains no scores")
        write_targets(args.targets_output, rows, args.temperature)
        return

    prompt_module, build_messages = load_prompt(args.prompt_module)
    candidates = load_candidates("train", args.data_dir)
    examples = training_examples(
        load_questions("train", args.data_dir),
        read_jsonl(args.data_dir / "targets_human_train.jsonl"),
    )
    all_questions = len(examples)
    if args.sample:
        examples = random.Random(args.seed).sample(examples, args.sample)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        device = "cuda"
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    elif torch.backends.mps.is_available():
        device, dtype = "mps", torch.float16
    else:
        device, dtype = "cpu", torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, torch_dtype=dtype, device_map={"": device},
    ).eval()
    rows = []
    args.raw_output.parent.mkdir(parents=True, exist_ok=True)
    with args.raw_output.open("x", buffering=1) as raw:
        for i, (question, reference) in enumerate(examples, start=1):
            row = score_question(model, tokenizer, build_messages, question, reference,
                                 candidates[question["paper_id"]], args.batch_size)
            raw.write(json.dumps(row, allow_nan=False) + "\n")
            rows.append(row)
            if args.progress_every and (i == 1 or i % args.progress_every == 0):
                print(f"Scored {i}/{len(examples)} questions", flush=True, file=sys.stderr)
    report = summarize(rows)
    report["estimated_full_hours"] = report["mean_seconds_per_question"] * all_questions / 3600
    report["device"] = torch.cuda.get_device_name() if device == "cuda" else device
    report["model"] = args.model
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


if __name__ == "__main__":
    main()
