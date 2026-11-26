"""Compare evidence selectors against the human-supervised selector on development.

For each selector (top-k of its ranked_ids) and each question group, reports:
  - Evidence-F1 (official paragraph F1, max over references) and Recall@k on
    questions with an eligible reference (max over eligible references);
  - agreement with the reference selector (default: human): mean top-k overlap,
    Jaccard, share of questions with the same top-1;
  - what it picks: share of picks that are captions, and where picked paragraphs
    sit in the paper (early < 1/3 <= middle < 2/3 <= late);
  - Answer-F1, when a per-question score file is given with --answers.
Paired differences against the reference get the same paper-cluster bootstrap as
analysis_rq1.py (4,000 draws, seed 20261116).

Groups: all; answer type of the first reference (the same diagnostic grouping as
the midway type table); position of the latest gold paragraph of the first eligible
reference (same as analysis_rq1.py); whether any reference cites a figure/table.

Also writes one CSV row per question and selector, for scatter plots and for
picking the RQ3 disagreement set (sort by overlap with the reference).

Usage (from the project root):
  python code/analysis_selectors.py \
      --sel human=outputs/selectors/human/selections_human_dev.jsonl \
      --sel utility_tau0.1=.../tau0p1/selections_utility_dev.jsonl \
      --answers human=outputs/c/qlora-dev/human/scores_human_dev.jsonl \
      --out outputs/analysis/selectors_k3.json
"""
import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "third_party"))
from analysis_rq1 import bootstrap  # noqa: E402
from common import load_candidates, load_questions, read_jsonl  # noqa: E402
from qasper_evaluator import paragraph_f1_score  # noqa: E402

TYPES = ["extractive", "abstractive", "boolean", "none"]
POSITIONS = ["early", "middle", "late", "captions only", "no eligible evidence"]


def name_path(s):
    name, _, path = s.partition("=")
    if not path:
        raise argparse.ArgumentTypeError(f"expected name=path, got {s!r}")
    return name, Path(path)


def third(p):
    return "early" if p < 1 / 3 else "middle" if p < 2 / 3 else "late"


def question_groups(q, lookup):
    groups = ["all", f"type: {q['references'][0]['type']}",
              "cites figure/table" if q["has_float_evidence"] else "text-only evidence"]
    ref = next((r for r in q["references"] if r["eligible"]), None)
    if ref is None:
        pos = "no eligible evidence"
    else:
        paras = [lookup[i]["position"] for i in ref["evidence_ids"] if lookup[i]["type"] == "paragraph"]
        pos = third(max(paras)) if paras else "captions only"
    return groups + [f"position: {pos}"]


def per_question(q, ids, ref_ids, lookup):
    refs = q["references"]
    pred = [lookup[i]["eval_string"] for i in ids]
    elig = [r for r in refs if r["eligible"]]
    inter = len(set(ids) & set(ref_ids))
    union = len(set(ids) | set(ref_ids))
    picked = [lookup[i] for i in ids]
    return {
        "evidence_f1": max(paragraph_f1_score(pred, r["evidence"]) for r in refs),
        "recall": max((len(set(ids) & set(r["evidence_ids"])) / len(r["evidence_ids"]) for r in elig),
                      default=None),
        "overlap": inter,
        "jaccard": inter / union if union else 1.0,
        "same_top1": float(bool(ids) and bool(ref_ids) and ids[0] == ref_ids[0]),
        "n_captions": sum(c["type"] == "caption" for c in picked),
        "para_thirds": [third(c["position"]) for c in picked if c["type"] == "paragraph"],
    }


def avg(xs, scale=100):
    xs = [x for x in xs if x is not None]
    return round(scale * sum(xs) / len(xs), 2) if xs else None


def summarize(rows, k):
    n_picks = sum(len(r["para_thirds"]) + r["n_captions"] for r in rows) or 1
    out = {
        "n": len(rows),
        "evidence_f1": avg([r["evidence_f1"] for r in rows]),
        "recall_at_k": avg([r["recall"] for r in rows]),
        "n_recall": sum(r["recall"] is not None for r in rows),
        "mean_overlap_with_ref": avg([r["overlap"] for r in rows], scale=1),
        "jaccard_with_ref": avg([r["jaccard"] for r in rows]),
        "same_top1_as_ref": avg([r["same_top1"] for r in rows]),
        "pct_picks_caption": round(100 * sum(r["n_captions"] for r in rows) / n_picks, 2),
    }
    for t in ("early", "middle", "late"):
        out[f"pct_picks_{t}"] = round(100 * sum(r["para_thirds"].count(t) for r in rows) / n_picks, 2)
    if rows and "answer_f1" in rows[0]:
        out["answer_f1"] = avg([r["answer_f1"] for r in rows])
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sel", type=name_path, action="append", required=True, help="name=selections.jsonl")
    ap.add_argument("--answers", type=name_path, action="append", default=[],
                    help="name=scores_<cond>_dev.jsonl (per-question answer_f1); name must match a --sel")
    ap.add_argument("--ref", default="human", help="selector the others are compared against")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--n_boot", type=int, default=4000)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    questions = load_questions("dev", args.data_dir)
    cands = load_candidates("dev", args.data_dir)
    lookup = {c["id"]: c for cs in cands.values() for c in cs}
    qids = [q["question_id"] for q in questions]
    paper_of = {q["question_id"]: q["paper_id"] for q in questions}

    sels = {name: {r["question_id"]: r["ranked_ids"][:args.k] for r in read_jsonl(path)} for name, path in args.sel}
    for name, s in sels.items():
        assert set(s) == set(qids), f"{name}: selections do not cover the {len(qids)} dev questions"
    assert args.ref in sels, f"--ref {args.ref} is not one of the --sel names"
    answers = {}
    for name, path in args.answers:
        assert name in sels, f"--answers {name} has no matching --sel"
        answers[name] = {r["question_id"]: r["answer_f1"] for r in read_jsonl(path)}
        assert set(answers[name]) == set(qids), f"{name}: answer scores do not cover the dev questions"

    groups_of = {q["question_id"]: question_groups(q, lookup) for q in questions}
    group_names = ["all"] + [f"type: {t}" for t in TYPES] + [f"position: {p}" for p in POSITIONS] \
        + ["cites figure/table", "text-only evidence"]

    rows = {}
    for name, s in sels.items():
        rows[name] = {}
        for q in questions:
            qid = q["question_id"]
            r = per_question(q, s[qid], sels[args.ref][qid], lookup)
            if name in answers:
                r["answer_f1"] = answers[name][qid]
            rows[name][qid] = r

    result = {"k": args.k, "ref": args.ref, "selectors": {n: str(p) for n, p in args.sel},
              "answers": {n: str(p) for n, p in args.answers}, "groups": {}, "contrasts": {}}
    for g in group_names:
        members = [q for q in qids if g in groups_of[q]]
        result["groups"][g] = {name: summarize([rows[name][q] for q in members], args.k) for name in sels}

    for name in sels:
        if name == args.ref:
            continue
        for g in ["all", "cites figure/table", "text-only evidence"]:
            members = [q for q in qids if g in groups_of[q]]
            metrics = [("evidence_f1", members),
                       ("recall", [q for q in members if rows[name][q]["recall"] is not None])]
            if name in answers and args.ref in answers:
                metrics.append(("answer_f1", members))
            for m, ms in metrics:
                a = {q: rows[name][q][m] for q in ms}
                b = {q: rows[args.ref][q][m] for q in ms}
                result["contrasts"][f"{name} - {args.ref} | {m} | {g}"] = bootstrap(
                    ms, a, b, paper_of, n=args.n_boot)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    csv_path = args.out.with_suffix(".per_question.csv")
    fields = ["question_id", "paper_id", "selector", "answer_type", "position", "cites_float",
              "evidence_f1", "recall", "answer_f1", "overlap", "jaccard", "same_top1", "n_captions", "top_k"]
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for q in questions:
            qid = q["question_id"]
            g = groups_of[qid]
            for name in sels:
                r = rows[name][qid]
                w.writerow({"question_id": qid, "paper_id": q["paper_id"], "selector": name,
                            "answer_type": q["references"][0]["type"],
                            "position": g[3].split(": ", 1)[1], "cites_float": q["has_float_evidence"],
                            "evidence_f1": round(r["evidence_f1"], 4),
                            "recall": "" if r["recall"] is None else round(r["recall"], 4),
                            "answer_f1": "" if r.get("answer_f1") is None else round(r["answer_f1"], 4),
                            "overlap": r["overlap"], "jaccard": round(r["jaccard"], 4),
                            "same_top1": int(r["same_top1"]), "n_captions": r["n_captions"],
                            "top_k": " ".join(sels[name][qid])})
    print(f"wrote {args.out} and {csv_path}")


if __name__ == "__main__":
    main()
