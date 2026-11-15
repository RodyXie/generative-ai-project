"""Evaluate a selections file (BM25, either selector, oracle, ...) as evidence prediction.

Reports, with the OFFICIAL evaluator's paragraph F1 (max over references):
  - Evidence F1 on all questions (unanswerable references have empty gold evidence, so
    any nonempty selection scores 0 against them; this matches the official metric)
  - Evidence F1 on the answerable subset (questions with >= 1 answerable reference)
  - Recall@k on questions with an eligible (fully mapped) reference, max over references
  - the same numbers split by whether the question cites a figure/table

Usage:
  python code/eval_selection.py --selections outputs/selectors/human/selections_human_dev.jsonl --k 3
  python code/eval_selection.py --oracle --split dev     # sanity check with gold evidence ids
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "third_party"))
from qasper_evaluator import paragraph_f1_score  # noqa: E402

from common import load_candidates, load_questions, read_jsonl  # noqa: E402


def mean(x):
    return sum(x) / len(x) if x else float("nan")


def evaluate(questions, cands, chosen_ids):
    """chosen_ids: question_id -> list of candidate ids (already cut to k)."""
    eval_str = {c["id"]: c["eval_string"] for cs in cands.values() for c in cs}
    rows = []
    for q in questions:
        ids = chosen_ids.get(q["question_id"], [])
        pred = [eval_str[i] for i in ids]
        refs = q["references"]
        ev_f1 = max(paragraph_f1_score(pred, r["evidence"]) for r in refs)
        answerable = any(r["type"] != "none" for r in refs)
        ans_f1 = max([paragraph_f1_score(pred, r["evidence"]) for r in refs if r["type"] != "none"],
                     default=None)
        elig = [r for r in refs if r["eligible"]]
        recall = max((len(set(ids) & set(r["evidence_ids"])) / len(r["evidence_ids"]) for r in elig),
                     default=None)
        rows.append({"float": q["has_float_evidence"], "ev_f1": ev_f1,
                     "ev_f1_answerable": ans_f1 if answerable else None, "recall": recall})

    def summarize(rs):
        return {"n_questions": len(rs),
                "evidence_f1_all": round(100 * mean([r["ev_f1"] for r in rs]), 2),
                "evidence_f1_answerable": round(100 * mean([r["ev_f1_answerable"] for r in rs
                                                             if r["ev_f1_answerable"] is not None]), 2),
                "recall_at_k_eligible": round(100 * mean([r["recall"] for r in rs if r["recall"] is not None]), 2)}

    return {"all": summarize(rows),
            "cites_figure_or_table": summarize([r for r in rows if r["float"]]),
            "text_only_evidence": summarize([r for r in rows if not r["float"]])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selections", type=Path)
    ap.add_argument("--oracle", action="store_true", help="use gold evidence of the first eligible reference")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    args = ap.parse_args()

    questions = load_questions(args.split, args.data_dir)
    cands = load_candidates(args.split, args.data_dir)
    if args.oracle:
        chosen = {q["question_id"]: next((r["evidence_ids"] for r in q["references"] if r["eligible"]), [])
                  for q in questions}
        name = "oracle (first eligible reference, no k cut)"
    else:
        sel = read_jsonl(args.selections)
        chosen = {s["question_id"]: s["ranked_ids"][:args.k] for s in sel}
        questions = [q for q in questions if q["question_id"] in chosen]
        name = f"{args.selections.name} top-{args.k}"
    result = {"selections": name, **evaluate(questions, cands, chosen)}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
