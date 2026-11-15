"""Human-supervised selector targets.

For each question, take every *eligible* annotation (answerable, nonempty evidence, every
evidence string mapped to a candidate), put a uniform distribution over its mapped evidence,
and average across annotations. Questions with no eligible annotation get no target line
(they are excluded from selector training but stay in QA evaluation).

Output format (shared with the utility targets, so one trainer handles both):
  {"question_id": ..., "paper_id": ..., "targets": {candidate_id: probability, ...}}
Candidates not listed have probability 0.

Usage:
  python code/make_targets_human.py --split train
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="train")
    ap.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    args = ap.parse_args()

    n_q, n_written = 0, 0
    out_path = args.data_dir / f"targets_human_{args.split}.jsonl"
    with open(args.data_dir / f"questions_{args.split}.jsonl") as fin, open(out_path, "w") as fout:
        for line in fin:
            q = json.loads(line)
            n_q += 1
            refs = [r for r in q["references"] if r["eligible"]]
            if not refs:
                continue
            t = defaultdict(float)
            for r in refs:
                for cid in r["evidence_ids"]:
                    t[cid] += 1.0 / len(r["evidence_ids"]) / len(refs)
            assert abs(sum(t.values()) - 1.0) < 1e-6
            fout.write(json.dumps({"question_id": q["question_id"], "paper_id": q["paper_id"],
                                   "targets": dict(t)}) + "\n")
            n_written += 1
    print(f"{args.split}: {n_written}/{n_q} questions have human targets -> {out_path}")


if __name__ == "__main__":
    main()
