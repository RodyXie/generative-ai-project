"""Robustness check C (dev only): score every eligible reference of multi-reference train questions.

Reuses score_question from code/provenance/score_utility_bf16_checked.py unchanged, with the
same frozen Qwen2.5-7B-Instruct + QLoRA adapter (BF16) and prompt. The first reference is
rescored too, so its utilities can be compared with the committed tau=0.1 targets.
Run from the repository root on a CUDA GPU.
"""
import argparse, json, sys, time
from pathlib import Path

import torch

sys.path[:0] = ["code", "code/provenance"]
from common import load_candidates, load_questions  # noqa: E402
from score_utility_bf16_checked import load_prompt, score_question  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--revision", default="a09a35458c702b33eeacc393d103063234e8bc28")
    ap.add_argument("--adapter", type=Path, default=Path("outputs/c/qlora-train-3/adapter"))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    questions = [q for q in load_questions("train", args.data_dir)
                 if sum(r["eligible"] for r in q["references"]) > 1]
    cands = load_candidates("train", args.data_dir)
    print(f"{len(questions)} train questions with more than one eligible reference", flush=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel
    assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    model = AutoModelForCausalLM.from_pretrained(args.model, revision=args.revision, torch_dtype=torch.bfloat16,
                                                 device_map={"": "cuda"}, use_safetensors=True).eval()
    model = PeftModel.from_pretrained(model, str(args.adapter), device_map={"": "cuda"}).eval()
    _, build_messages = load_prompt("c_prompt")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(args.out, "w") as f:
        for i, q in enumerate(questions, 1):
            eligible = [r for r in q["references"] if r["eligible"]]
            for rank, ref in enumerate(eligible):
                row = score_question(model, tok, build_messages, q, ref, cands[q["paper_id"]], args.batch_size)
                row["reference_rank"] = rank
                f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{i}/{len(questions)} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
