"""Rank candidates with a SAVED selector, without training (for the held-out test run).

Uses exactly the prediction step of train_selector.py: the same score() function,
candidate_text() with section prefixes, max_len 256, chunks of 64, descending scores,
top-10 kept, scores rounded to 4 decimals. Only the question text and the candidate pool
are read; reference answers and evidence are never touched.

Besides the selections file, writes <out>.manifest.json with SHA-256 of the model files,
the candidate and question files, this script and the output, plus a coverage check.

Usage (from the project root):
  # 1. reproduce the delivered dev rankings first
  python code/predict_selector.py --model_dir outputs/selectors/human/model --split dev \
      --method human --out /tmp/selections_human_dev.jsonl
  # 2. then the test rankings
  python code/predict_selector.py --model_dir outputs/selectors/human/model --split test \
      --method human --out outputs/selectors/human/selections_human_test.jsonl
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent))
from common import candidate_text, load_candidates, load_questions, write_jsonl  # noqa: E402
from train_selector import pick_device, score  # noqa: E402


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def coverage(rows, cands, questions, k_min=3):
    pools = {p: {c["id"] for c in cs} for p, cs in cands.items()}
    qpaper = {q["question_id"]: q["paper_id"] for q in questions}
    ids = [r["question_id"] for r in rows]
    problems = []
    for r in rows:
        if qpaper.get(r["question_id"]) != r["paper_id"]:
            problems.append(f"{r['question_id']}: wrong paper_id")
        if len(set(r["ranked_ids"])) != len(r["ranked_ids"]):
            problems.append(f"{r['question_id']}: duplicate ids")
        if not set(r["ranked_ids"]) <= pools[r["paper_id"]]:
            problems.append(f"{r['question_id']}: id outside the paper's pool")
        if len(r["ranked_ids"]) < min(k_min, len(pools[r["paper_id"]])):
            problems.append(f"{r['question_id']}: fewer than {k_min} ids")
        if any(a < b for a, b in zip(r["scores"], r["scores"][1:])):
            problems.append(f"{r['question_id']}: scores not non-increasing")
    return {"questions": len(ids), "unique_questions": len(set(ids)),
            "expected_questions": len(qpaper), "all_questions_covered": set(ids) == set(qpaper),
            "papers": len({r["paper_id"] for r in rows}), "problems": problems[:20],
            "n_problems": len(problems), "passed": not problems and set(ids) == set(qpaper) and
            len(ids) == len(set(ids))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model_dir", type=Path, required=True)
    ap.add_argument("--split", required=True)
    ap.add_argument("--method", required=True, help="value of the method field, e.g. human")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--chunk", type=int, default=64)
    ap.add_argument("--save_top", type=int, default=10)
    ap.add_argument("--no_section", action="store_true")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = pick_device(args.device)
    tok = AutoTokenizer.from_pretrained(args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir).to(device).eval()
    cands = load_candidates(args.split, args.data_dir)
    questions = load_questions(args.split, args.data_dir)
    use_section = not args.no_section

    out, t0 = [], time.time()
    with torch.no_grad():
        for q in questions:
            cs = cands[q["paper_id"]]
            s = score(model, tok, q["question"], [candidate_text(c, use_section) for c in cs],
                      device, args.max_len, chunk=args.chunk)
            top = torch.argsort(s, descending=True)[:args.save_top].tolist()
            out.append({"question_id": q["question_id"], "paper_id": q["paper_id"], "method": args.method,
                        "ranked_ids": [cs[j]["id"] for j in top], "scores": [round(s[j].item(), 4) for j in top]})
    seconds = time.time() - t0
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out, out)

    manifest = {
        "split": args.split, "method": args.method, "device": str(device), "seconds": round(seconds, 1),
        "torch": torch.__version__,
        "settings": {"max_len": args.max_len, "chunk": args.chunk, "save_top": args.save_top,
                     "section_prefix": use_section},
        "model_dir": str(args.model_dir),
        "model_sha256": {p.name: sha256(p) for p in sorted(args.model_dir.iterdir()) if p.is_file()},
        "candidates_sha256": sha256(args.data_dir / f"candidates_{args.split}.jsonl"),
        "questions_sha256": sha256(args.data_dir / f"questions_{args.split}.jsonl"),
        "script_sha256": {n: sha256(Path(__file__).parent / n)
                          for n in ("predict_selector.py", "train_selector.py", "common.py")},
        "output": str(args.out), "output_sha256": sha256(args.out),
        "coverage": coverage(out, cands, questions),
    }
    manifest_path = args.out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({k: manifest[k] for k in ("split", "seconds", "output_sha256", "coverage")}, indent=2))


if __name__ == "__main__":
    main()
