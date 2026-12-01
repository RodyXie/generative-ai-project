"""Verify C's main table and the 793-question oracle comparison from per-question files.

Run from the project root ($C). Read-only; prints JSON to stdout.
"""
import hashlib
import json
import random
import sys
from pathlib import Path

C = Path.cwd()
CONDS = ["question-only", "full4k", "full16k", "bm25", "human", "utility"]


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def boot(qids, a, b, paper, n=4000, seed=20261116):
    byp = {}
    for q in qids:
        byp.setdefault(paper[q], []).append(a[q] - b[q])
    ps = list(byp)
    rng = random.Random(seed)
    st = []
    for _ in range(n):
        t = c = 0
        for _ in ps:
            d = byp[ps[rng.randrange(len(ps))]]
            t += sum(d)
            c += len(d)
        st.append(100 * t / c)
    st.sort()
    return round(100 * sum(a[q] - b[q] for q in qids) / len(qids), 2), [round(st[int(.025 * n)], 2), round(st[int(.975 * n) - 1], 2)], len(ps)


out = {"main": {}, "checks": {}}
scores, paper, ref_ids = {}, {}, None
for c in CONDS:
    d = C / "outputs/c/qlora-dev" / c
    s = rj(d / f"scores_{c}_dev.jsonl")
    p = rj(d / f"predictions_{c}_dev.jsonl")
    rec = rj(d / "records_dev.jsonl")
    run = json.load(open(d / "run.json"))
    met = json.load(open(d / f"metrics_{c}_dev.json"))
    ids = [r["question_id"] for r in s]
    assert len(ids) == len(set(ids)) == 1005, c
    assert set(ids) == {r["question_id"] for r in p}, c
    if ref_ids is None:
        ref_ids = set(ids)
    assert set(ids) == ref_ids, c
    scores[c] = {r["question_id"]: r["answer_f1"] for r in s}
    for r in s:
        paper[r["question_id"]] = r["paper_id"]
    off = met.get("official", met)
    af = off.get("Answer F1", met.get("answer_f1"))
    sig = run["comparison_signature"]
    out["main"][c] = {
        "n": len(ids),
        "answer_f1_mean_per_question": round(100 * sum(scores[c].values()) / 1005, 2),
        "answer_f1_metrics_json": round(100 * af if af <= 1 else af, 2),
        "evidence_f1": round(100 * sum(r["evidence_f1"] for r in s) / 1005, 2) if c in ("bm25", "human", "utility") else None,
        "empty": sum(r["trace"]["empty_answer"] for r in rec),
        "hit_cap": sum(r["trace"]["hit_output_limit"] for r in rec),
        "status": run["status"], "prompt_version": run["prompt_version"],
        "revision": run["model_revision"],
        "adapter_sha256": sig.get("adapter_sha256"),
        "dtype": sig.get("dtype"),
        "generation": sig.get("generation"),
        "prompt_sha256": sig.get("prompt_sha256"),
        "selection_sha256": run["resume_contract"].get("selection_sha256"),
    }

# selections hashes on disk
for name, p in {"bm25": "outputs/selectors/bm25/selections_bm25_dev.jsonl",
                "human": "outputs/selectors/human/selections_human_dev.jsonl",
                "utility_tau1.0": "outputs/selectors/utility/selections_utility_dev.jsonl"}.items():
    out["checks"][f"sha256 {name}"] = sha(C / p)

# human vs utility paired
out["checks"]["utility-human (this script, same seed)"] = boot(sorted(ref_ids), scores["utility"], scores["human"], paper)

# oracle 793
oids = json.load(open(C / "outputs/c/oracle-first-eligible-dev-ids.json"))["question_ids"]
assert len(oids) == len(set(oids)) == 793
os_ = rj(C / "outputs/c/oracle-adapted-dev/scores_oracle_dev.jsonl")
orc = {r["question_id"]: r["answer_f1"] for r in os_}
assert set(orc) == set(oids), "oracle scores != id list"
assert set(oids) <= ref_ids
o = {"n": 793, "papers": len({paper[q] for q in oids}), "oracle": round(100 * sum(orc.values()) / 793, 2)}
for c in CONDS:
    o[c] = round(100 * sum(scores[c][q] for q in oids) / 793, 2)
o["oracle-human"] = boot(oids, orc, scores["human"], paper)
o["oracle-utility"] = boot(oids, orc, scores["utility"], paper)
o["human-utility"] = boot(oids, scores["human"], scores["utility"], paper)
o["oracle-full16k"] = boot(oids, orc, scores["full16k"], paper)
oracle_run = json.load(open(C / "outputs/c/oracle-adapted-dev/run.json"))
o["oracle_adapter_sha256"] = oracle_run["comparison_signature"].get("adapter_sha256")
o["oracle_generation"] = oracle_run["comparison_signature"].get("generation")
cfg = json.load(open(C / "configs/c_oracle_subset_dev.json"))
o["config_746_questions"] = len(cfg["questions"]) if isinstance(cfg["questions"], list) else cfg["questions"]
o["config_rule"] = cfg.get("rule")
qlist = cfg["questions"] if isinstance(cfg["questions"], list) else []
if qlist:
    qs = {x if isinstance(x, str) else x.get("question_id") for x in qlist}
    o["config_subset_of_793"] = qs <= set(oids)
out["oracle"] = o
print(json.dumps(out, indent=1, default=str))
