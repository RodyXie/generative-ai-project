"""RQ1 analysis: when does top-k selection beat a full-text prefix?

Groups development questions by where the gold evidence sits, then compares
per-question Answer-F1 across generator conditions. Also gives paper-cluster
bootstrap intervals for paired differences.

Gold evidence = the first eligible reference's evidence ids (the same reference
the oracle and the utility scorer use). Two groupings:
  1. position: the latest gold paragraph's relative position in the paper
     (early < 1/3 <= middle < 2/3 <= late); caption-only evidence is its own group.
  2. coverage: whether every gold candidate's full text appears in the evidence
     actually shown to the full4k / full16k generator (read from C's inputs file),
     so it measures truncation directly, without re-tokenizing.

Usage (from the project root):
  python code/analysis_rq1.py --run_dir outputs/c/qlora-dev --out outputs/analysis/rq1_qlora.json
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import candidate_text, load_candidates, load_questions, read_jsonl  # noqa: E402

CONDITIONS = ["question-only", "full4k", "full16k", "bm25", "human", "utility"]
CONTRASTS = [("human", "bm25"), ("human", "full4k"), ("full16k", "human"),
             ("full16k", "full4k"), ("utility", "human")]


def load_scores(run_dir):
    scores = {}
    for c in CONDITIONS:
        path = Path(run_dir) / c / f"scores_{c}_dev.jsonl"
        if path.exists():
            scores[c] = {r["question_id"]: r["answer_f1"] for r in read_jsonl(path)}
    return scores


def shown_evidence(run_dir, condition):
    """question_id -> the user message actually given to the generator."""
    path = Path(run_dir) / condition / "inputs_dev.jsonl"
    if not path.exists():
        return None
    out = {}
    for r in read_jsonl(path):
        user = next(m["content"] for m in r["messages"] if m["role"] == "user")
        out[r["question_id"]] = user
    return out


def gold_info(questions, cands, shown):
    info = {}
    for q in questions:
        ref = next((r for r in q["references"] if r["eligible"]), None)
        row = {"paper_id": q["paper_id"], "position": "no eligible evidence", "coverage": {}}
        if ref is not None:
            lookup = {c["id"]: c for c in cands[q["paper_id"]]}
            gold = [lookup[i] for i in ref["evidence_ids"]]
            paras = [c["position"] for c in gold if c["type"] == "paragraph"]
            if not paras:
                row["position"] = "captions only"
            else:
                p = max(paras)
                row["position"] = "early" if p < 1 / 3 else "middle" if p < 2 / 3 else "late"
            for cond, text in shown.items():
                if text is not None:
                    row["coverage"][cond] = all(candidate_text(c) in text[q["question_id"]] for c in gold)
        info[q["question_id"]] = row
    return info


def mean(xs):
    return 100 * sum(xs) / len(xs) if xs else None


def bootstrap(qids, a, b, paper_of, n=4000, seed=20261116):
    """Paper-cluster bootstrap of mean(a - b); resample papers, keep their questions."""
    by_paper = {}
    for q in qids:
        by_paper.setdefault(paper_of[q], []).append(a[q] - b[q])
    papers = list(by_paper)
    rng = random.Random(seed)
    stats = []
    for _ in range(n):
        tot = cnt = 0
        for _ in papers:
            d = by_paper[papers[rng.randrange(len(papers))]]
            tot += sum(d)
            cnt += len(d)
        stats.append(100 * tot / cnt)
    stats.sort()
    point = 100 * sum(a[q] - b[q] for q in qids) / len(qids)
    return {"diff": round(point, 2), "ci95": [round(stats[int(0.025 * n)], 2), round(stats[int(0.975 * n) - 1], 2)],
            "n_questions": len(qids), "n_papers": len(papers)}


def table(qids_by_group, scores):
    out = {}
    for g, qids in qids_by_group.items():
        out[g] = {"n": len(qids), **{c: round(mean([s[q] for q in qids]), 2) for c, s in scores.items()}}
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_boot", type=int, default=4000)
    args = ap.parse_args()

    questions = load_questions("dev", args.data_dir)
    cands = load_candidates("dev", args.data_dir)
    scores = load_scores(args.run_dir)
    shown = {c: shown_evidence(args.run_dir, c) for c in ("full4k", "full16k")}
    info = gold_info(questions, cands, shown)
    paper_of = {q: r["paper_id"] for q, r in info.items()}
    all_q = list(info)
    for c, s in scores.items():
        assert set(s) == set(all_q), f"{c}: scores do not cover the 1,005 dev questions"

    groups = {"all": all_q}
    for name in ["early", "middle", "late", "captions only", "no eligible evidence"]:
        groups[f"position: {name}"] = [q for q in all_q if info[q]["position"] == name]
    for cond in ("full4k", "full16k"):
        if shown[cond] is not None:
            groups[f"gold fully inside {cond}"] = [q for q in all_q if info[q]["coverage"].get(cond) is True]
            groups[f"gold cut by {cond}"] = [q for q in all_q if info[q]["coverage"].get(cond) is False]

    result = {"run_dir": args.run_dir, "conditions": sorted(scores), "groups": table(groups, scores), "contrasts": {}}
    for a, b in CONTRASTS:
        if a in scores and b in scores:
            for g in ["all"] + [g for g in groups if g.startswith("gold cut") or g.startswith("gold fully")]:
                if groups[g]:
                    result["contrasts"][f"{a} - {b} | {g}"] = bootstrap(
                        groups[g], scores[a], scores[b], paper_of, n=args.n_boot)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
