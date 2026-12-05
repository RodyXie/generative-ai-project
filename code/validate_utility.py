"""Validate full utility scores or dev rankings before handoff (no model needed)."""
import argparse, json, math
from common import load_candidates, load_questions, read_jsonl

def validate(path, kind):
    split = "train" if kind == "raw" else "dev"
    questions = load_questions(split)
    if kind == "raw":
        questions = [q for q in questions if any(r["eligible"] for r in q["references"])]
    expected = {q["question_id"]: q for q in questions}
    candidates = load_candidates(split)
    rows = read_jsonl(path)
    assert len(rows) == len(expected), (len(rows), len(expected))
    assert len({r["question_id"] for r in rows}) == len(rows), "duplicate questions"
    assert {r["question_id"] for r in rows} == set(expected), "question coverage"
    for row in rows:
        q = expected[row["question_id"]]
        assert row["paper_id"] == q["paper_id"]
        pool = {c["id"] for c in candidates[q["paper_id"]]}
        if kind == "raw":
            assert set(row["utility"]) == pool == set(row["with_evidence_log_probs"])
            ref = next(r for r in q["references"] if r["eligible"])
            assert row["annotation_id"] == ref["annotation_id"]
            assert row["gold_ids"] == ref["evidence_ids"]
            assert row["answer_tokens"] > 0 and math.isfinite(row["baseline_log_prob"])
            for cid, value in row["utility"].items():
                lp = row["with_evidence_log_probs"][cid]
                assert math.isfinite(lp) and math.isfinite(value)
                assert math.isclose(value, (lp-row["baseline_log_prob"])/row["answer_tokens"], abs_tol=1e-7)
        else:
            ids, scores = row["ranked_ids"], row["scores"]
            assert row["method"] == "utility"
            assert len(ids) == min(10, len(pool)) == len(scores)
            assert len(ids) == len(set(ids)) and set(ids) <= pool
            assert all(math.isfinite(s) for s in scores)
            assert scores == sorted(scores, reverse=True)
    print(json.dumps({"status":"passed", "kind":kind, "questions":len(rows)}))

if __name__ == "__main__":
    p=argparse.ArgumentParser(); p.add_argument("kind",choices=["raw","selections"]);p.add_argument("path")
    a=p.parse_args();validate(a.path,a.kind)
