"""Align A's per-question selector CSV (k=3) with C's per-question answers for human, BM25 and
utility tau=1.0/0.3/0.1; write the RQ3 candidate pool and B's scatter table. Read-only on inputs.

Run from $C:  python3 -I build_rq3.py <A's selectors_k3.per_question.csv> <out_dir>

The pool is sorted for the final comparison, human vs utility tau=0.1: fewest shared top-3
candidates first, then the largest |Answer F1 gap|.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

a_csv, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

# A's selector name -> (C run directory, C condition name, label used in outputs)
RUNS = {
    "human": ("outputs/c/qlora-dev/human", "human", "human"),
    "bm25": ("outputs/c/qlora-dev/bm25", "bm25", "bm25"),
    "utility_tau1.0": ("outputs/c/qlora-dev/utility", "utility", "tau1.0"),
    "utility_tau0.3": ("outputs/c/utility-temperatures/tau0p3", "utility", "tau0.3"),
    "utility_tau0.1": ("outputs/c/utility-temperatures/tau0p1", "utility", "tau0.1"),
}
TAUS = ("1.0", "0.3", "0.1")
MAIN = "0.1"  # final utility version


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


rows = list(csv.DictReader(open(a_csv)))
A = {}
for r in rows:
    A.setdefault(r["selector"], {})[r["question_id"]] = r
for s in RUNS:
    assert len(A[s]) == 1005, s

pred, score, cap, cand = {}, {}, {}, {}
for sel, (d, c, _) in RUNS.items():
    d = Path(d)
    pred[sel] = {r["question_id"]: r["predicted_answer"] for r in rj(d / f"predictions_{c}_dev.jsonl")}
    score[sel] = {r["question_id"]: r for r in rj(d / f"scores_{c}_dev.jsonl")}
    recs = rj(d / "records_dev.jsonl")
    cap[sel] = {r["question_id"]: r["trace"]["hit_output_limit"] for r in recs}
    cand[sel] = {r["question_id"]: r["trace"]["candidate_ids"] for r in recs}

checks = Counter()
qids = sorted(A["human"])
for sel in RUNS:
    assert set(pred[sel]) == set(qids) == set(score[sel]), sel
    for q in qids:
        if set(A[sel][q]["top_k"].split()) != set(cand[sel][q]):
            checks[f"{sel}: A top-3 != C generator candidates"] += 1
        if A[sel][q]["answer_f1"] != "" and abs(float(A[sel][q]["answer_f1"]) - score[sel][q]["answer_f1"]) > 1e-3:
            checks[f"{sel}: A answer_f1 != C score"] += 1
        if abs(float(A[sel][q]["evidence_f1"]) - score[sel][q]["evidence_f1"]) > 1e-3:
            checks[f"{sel}: A evidence_f1 != C score"] += 1
    checks[f"{sel}: questions aligned"] = len(qids)
mismatches = {k: v for k, v in checks.items() if "!=" in k}
assert not mismatches, mismatches

questions = {q["question_id"]: q for q in rj("data/processed/questions_dev.jsonl")}
pct = lambda x: round(100 * x, 1)
U = {t: f"utility_tau{t}" for t in TAUS}

fields = (["question_id", "paper_id", "answer_type", "position", "cites_float"]
          + [f"overlap_tau{t}" for t in TAUS]
          + ["evF1_human"] + [f"evF1_tau{t}" for t in TAUS]
          + ["ansF1_human"] + [f"ansF1_tau{t}" for t in TAUS]
          + [f"ansF1_gap_human_minus_tau{t}" for t in TAUS]
          + [f"same_answer_text_tau{t}" for t in TAUS]
          + ["cap_hit_human"] + [f"cap_hit_tau{t}" for t in TAUS]
          + ["top3_human"] + [f"top3_tau{t}" for t in TAUS]
          + ["question", "answer_human"] + [f"answer_tau{t}" for t in TAUS])
pool = []
for q in qids:
    h = A["human"][q]
    ah = score["human"][q]["answer_f1"]
    row = {"question_id": q, "paper_id": h["paper_id"], "answer_type": h["answer_type"],
           "position": h["position"], "cites_float": h["cites_float"],
           "evF1_human": pct(float(h["evidence_f1"])), "ansF1_human": pct(ah),
           "cap_hit_human": cap["human"][q], "top3_human": h["top_k"],
           "question": questions[q]["question"], "answer_human": pred["human"][q]}
    for t in TAUS:
        s = U[t]
        au = score[s][q]["answer_f1"]
        row.update({
            f"overlap_tau{t}": int(A[s][q]["overlap"]),
            f"evF1_tau{t}": pct(float(A[s][q]["evidence_f1"])),
            f"ansF1_tau{t}": pct(au),
            f"ansF1_gap_human_minus_tau{t}": pct(ah - au),
            f"same_answer_text_tau{t}": pred["human"][q].strip().lower() == pred[s][q].strip().lower(),
            f"cap_hit_tau{t}": cap[s][q],
            f"top3_tau{t}": A[s][q]["top_k"],
            f"answer_tau{t}": pred[s][q],
        })
    pool.append(row)
pool.sort(key=lambda r: (r[f"overlap_tau{MAIN}"], -abs(r[f"ansF1_gap_human_minus_tau{MAIN}"]), r["question_id"]))
with open(out / "rq3_candidate_pool_k3.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=fields)
    w.writeheader()
    w.writerows(pool)

# B's scatter: one question x one method per row
with open(out / "scatter_evidence_vs_answer_k3.csv", "w", newline="", encoding="utf-8-sig") as f:
    w = csv.writer(f)
    w.writerow(["question_id", "paper_id", "method", "generator", "k", "answer_type", "position", "cites_float",
                "evidence_f1_percent", "answer_f1_percent", "overlap_with_human"])
    for sel, (_, _, label) in RUNS.items():
        method = label if label in ("human", "bm25") else f"utility_{label}"
        for q in qids:
            r = A[sel][q]
            w.writerow([q, r["paper_id"], method, "qwen2.5-7b+qlora-train-3", 3, r["answer_type"], r["position"],
                        r["cites_float"], round(100 * score[sel][q]["evidence_f1"], 2),
                        round(100 * score[sel][q]["answer_f1"], 2), r["overlap"]])

summ = {"alignment_checks": dict(checks), "sorted_by": f"overlap_tau{MAIN}, then -|ansF1 gap human - tau{MAIN}|"}
for t in TAUS:
    summ[f"overlap_dist_tau{t}"] = dict(sorted(Counter(r[f"overlap_tau{t}"] for r in pool).items()))
    low = [r for r in pool if r[f"overlap_tau{t}"] <= 1]
    g = [r[f"ansF1_gap_human_minus_tau{t}"] for r in low]
    summ[f"tau{t}_overlap<=1"] = {
        "n": len(low), "answer_gap_zero": sum(x == 0 for x in g),
        "human_better": sum(x > 0 for x in g), "utility_better": sum(x < 0 for x in g),
        "same_answer_text": sum(r[f"same_answer_text_tau{t}"] for r in low),
        "cites_float": sum(r["cites_float"] == "True" for r in low),
        "by_type": dict(Counter(r["answer_type"] for r in low)),
    }
    summ[f"all1005_same_answer_text_tau{t}"] = sum(r[f"same_answer_text_tau{t}"] for r in pool)
sets = {t: {r["question_id"] for r in pool if r[f"overlap_tau{t}"] <= 1} for t in TAUS}
summ["overlap<=1 in all three taus"] = len(sets["1.0"] & sets["0.3"] & sets["0.1"])
json.dump(summ, open(out / "rq3_alignment_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1))
