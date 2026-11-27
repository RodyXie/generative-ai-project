"""Compare the two training signals directly: raw utility scores vs human evidence.

Uses the raw per-candidate utilities u(p) on the 2,172 eligible training questions
(B's qlora_train_raw.jsonl). Temperature only rescales u inside the softmax, so every
number here is the same for tau = 0.1, 0.3 and 1.0.

Per question, with gold = the scored reference's evidence ids (the first eligible one):
  - gold@1, gold@3: is a gold candidate the top-1 / in the top-3 by utility;
  - best gold rank (1 = top) and its percentile in the pool;
  - helps: share of questions where some candidate has u > 0 (adding it raises the
    answer's log probability at all);
  - near miss: the utility top-1 is not gold but is a body paragraph within one
    position of a gold paragraph in document order;
  - gold caption rank: for gold captions, their percentile by utility, vs gold paragraphs.
Split by answer type of the scored reference, by gold made of captions or paragraphs,
and by answer length in tokens.

Usage (from the project root):
  python code/analysis_utility_labels.py --raw <qlora_train_raw.jsonl> --out outputs/analysis/utility_labels_train.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from common import load_candidates, load_questions, read_jsonl  # noqa: E402


def pct(xs):
    xs = [x for x in xs if x is not None]
    return round(100 * sum(xs) / len(xs), 2) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 3) if xs else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    questions = {q["question_id"]: q for q in load_questions("train", args.data_dir)}
    cands = load_candidates("train", args.data_dir)
    lookup = {c["id"]: c for cs in cands.values() for c in cs}

    rows = []
    for r in read_jsonl(args.raw):
        q = questions[r["question_id"]]
        ref = next(x for x in q["references"] if x["annotation_id"] == r["annotation_id"])
        gold = set(r["gold_ids"])
        assert gold == set(ref["evidence_ids"]), r["question_id"]
        u = r["utility"]
        ranked = sorted(u, key=lambda c: -u[c])
        rank = {c: i + 1 for i, c in enumerate(ranked)}
        n = len(ranked)
        best = min(rank[g] for g in gold)
        gold_para_orders = {lookup[g]["order"] for g in gold if lookup[g]["type"] == "paragraph"}
        top1 = lookup[ranked[0]]
        near = (ranked[0] not in gold and top1["type"] == "paragraph"
                and any(abs(top1["order"] - o) <= 1 for o in gold_para_orders))
        types = {lookup[g]["type"] for g in gold}
        n_tok = r["answer_tokens"]
        rows.append({
            "type": ref["type"],
            "gold_kind": "captions only" if types == {"caption"} else "paragraphs only" if types == {"paragraph"}
            else "both",
            "length": "1-3 tokens" if n_tok <= 3 else "4-10 tokens" if n_tok <= 10 else ">10 tokens",
            "gold@1": ranked[0] in gold, "gold@3": bool(gold & set(ranked[:3])),
            "best_rank": best, "best_pct": 1 - (best - 1) / max(n - 1, 1),
            "helps": u[ranked[0]] > 0, "near_miss": near, "pool": n,
            "caption_pct": [1 - (rank[g] - 1) / max(n - 1, 1) for g in gold if lookup[g]["type"] == "caption"],
            "para_pct": [1 - (rank[g] - 1) / max(n - 1, 1) for g in gold if lookup[g]["type"] == "paragraph"],
        })

    def summarize(rs):
        cap = [x for r in rs for x in r["caption_pct"]]
        par = [x for r in rs for x in r["para_pct"]]
        return {"n": len(rs), "gold_at_1": pct([r["gold@1"] for r in rs]),
                "gold_at_3": pct([r["gold@3"] for r in rs]),
                "median_best_gold_rank": sorted(r["best_rank"] for r in rs)[len(rs) // 2],
                "mean_best_gold_percentile": pct([r["best_pct"] for r in rs]),
                "some_candidate_helps": pct([r["helps"] for r in rs]),
                "top1_near_miss": pct([r["near_miss"] for r in rs]),
                "gold_caption_mean_percentile": pct(cap) if cap else None,
                "gold_paragraph_mean_percentile": pct(par) if par else None,
                "mean_pool": mean([r["pool"] for r in rs])}

    groups = {"all": rows}
    for key, values in [("type", ["extractive", "abstractive", "boolean"]),
                        ("gold_kind", ["paragraphs only", "captions only", "both"]),
                        ("length", ["1-3 tokens", "4-10 tokens", ">10 tokens"])]:
        for v in values:
            groups[f"{key}: {v}"] = [r for r in rows if r[key] == v]
    result = {"raw": str(args.raw), "note": "temperature-free: raw utility ranks",
              "groups": {g: summarize(rs) for g, rs in groups.items() if rs}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    for g, s in result["groups"].items():
        print(f"{g:28s}", s)


if __name__ == "__main__":
    main()
