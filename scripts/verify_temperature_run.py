"""Verify one downloaded utility-temperature QA run and compare it with human and tau=1.0.

Run from $C (src/generative-ai-project):
  python3 -I <this> --tau 0.3 --dir outputs/c/utility-temperatures/tau0p3 --out <report.json> [--a-code <dir with A's code/>]

Read-only on the run directory. Re-scores predictions with the frozen c_evaluate.py into a temp dir.
Exit code 1 if any hard check fails.

Dev only (1,005 questions, *_dev file names, compares against outputs/c/qlora-dev). The held-out test run
needs its own checker (1,451 questions, *_test files, --split test --final-test); write it with the freeze protocol.
"""
import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

EXPECTED_SEL = {
    "0.1": "ae3f4515ca3d997398ca09847a095a7a4039f3871690607e20659bbfdb919a37",
    "0.3": "8becb865047abe29f43faa064b0dd809b6746b0784b9bd409f4eb15ea717d802",
    "1.0": "9b6dba0c221462cc8654ed4bc99f433f88c58fe19d6459566f3ebfc016d59af4",
}
B_EVIDENCE_F1 = {"0.1": 33.53, "0.3": 32.65, "1.0": 31.95}  # rody/bm25@700a8ad comparison.csv
FROZEN_KEYS = ["model", "revision", "dtype", "tokenizer", "prompt_sha256", "generation",
               "data_sha256", "code_sha256", "adapter_sha256"]
QLORA = Path("outputs/c/qlora-dev")


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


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
    return {"diff": round(100 * sum(a[q] - b[q] for q in qids) / len(qids), 2),
            "ci95": [round(st[int(.025 * n)], 2), round(st[int(.975 * n) - 1], 2)],
            "n_questions": len(qids), "n_papers": len(ps)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", required=True, choices=sorted(EXPECTED_SEL))
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--a-code", type=Path, help="checkout of yudi/data-selector (contains code/analysis_rq1.py)")
    args = ap.parse_args()
    d, fail, warn = args.dir, [], []
    rep = {"tau": args.tau, "dir": str(d)}

    def check(ok, msg):
        if not ok:
            fail.append(msg)
        return ok

    run = json.load(open(d / "run.json"))
    ref = json.load(open(QLORA / "utility/run.json"))
    check(run.get("status") == "complete" and run.get("completed_questions") == 1005, "run.json not complete/1005")
    check(run.get("condition") == "utility", "condition != utility")
    sel = run["resume_contract"].get("selection_sha256")
    rep["selection_sha256"] = sel
    check(sel == EXPECTED_SEL[args.tau], f"selection_sha256 {sel} != expected for tau={args.tau}")
    check(run.get("prompt_version") == ref.get("prompt_version"), "prompt_version differs")
    c_new, c_ref = run["resume_contract"]["comparison"], ref["resume_contract"]["comparison"]
    for k in FROZEN_KEYS:
        check(c_new.get(k) == c_ref.get(k), f"frozen field differs from tau=1.0 run: {k}")
    if c_new.get("environment") != c_ref.get("environment"):
        warn.append("environment block differs from tau=1.0 run (inspect; not a hard failure)")
        rep["environment_new"], rep["environment_ref"] = c_new.get("environment"), c_ref.get("environment")

    preds = rj(d / "predictions_utility_dev.jsonl")
    scores = rj(d / "scores_utility_dev.jsonl")
    recs = rj(d / "records_dev.jsonl")
    ids = [r["question_id"] for r in preds]
    ref_ids = {r["question_id"] for r in rj(QLORA / "human/scores_human_dev.jsonl")}
    check(len(ids) == len(set(ids)) == 1005, "predictions not 1005 unique ids")
    check(set(ids) == ref_ids, "question set differs from six-condition runs")
    check({r["question_id"] for r in scores} == ref_ids, "scores question set differs")

    # top-3 used by generator must be the top-3 of the selection file
    sel_path = Path(f"outputs/selectors/utility_temperatures/tau{args.tau.replace('.', 'p')}/selections_utility_dev.jsonl")
    if sel_path.exists():
        top = {r["question_id"]: set(r["ranked_ids"][:3]) for r in rj(sel_path)}
        bad = sum(top[r["question_id"]] != set(r["trace"]["candidate_ids"]) for r in recs)
        check(bad == 0, f"{bad} questions: generator candidates != top-3 of selection file")
    else:
        warn.append(f"{sel_path} not on disk locally; skipped top-3 check (copy B's file to enable)")

    # official re-score with the frozen evaluator
    with tempfile.TemporaryDirectory() as tmp:
        gold = d / "gold_subset_dev.json"
        subprocess.run([sys.executable, "code/c_evaluate.py", "--gold", str(gold), "--predictions",
                        str(d / "predictions_utility_dev.jsonl"), "--condition", "utility", "--out-dir", tmp],
                       check=True, capture_output=True, env={**os.environ, "PYTHONPATH": "code"})
        m_new = json.load(open(Path(tmp) / "metrics_utility_dev.json"))
    m_run = json.load(open(d / "metrics_utility_dev.json"))
    get = lambda m, k: m.get("official", m).get(k)
    check(abs(get(m_new, "Answer F1") - get(m_run, "Answer F1")) < 1e-9, "re-scored Answer F1 != saved metrics")
    af = {r["question_id"]: r["answer_f1"] for r in scores}
    ef = 100 * sum(r["evidence_f1"] for r in scores) / 1005
    rep["answer_f1"] = round(100 * get(m_run, "Answer F1"), 2)
    rep["answer_f1_by_type"] = {k: round(100 * v, 2) for k, v in get(m_run, "Answer F1 by type").items()}
    rep["evidence_f1"] = round(ef, 2)
    check(abs(ef - B_EVIDENCE_F1[args.tau]) < 0.01, f"evidence F1 {ef:.2f} != B's {B_EVIDENCE_F1[args.tau]}")
    rep["hit_cap"] = sum(r["trace"]["hit_output_limit"] for r in recs)
    rep["empty"] = sum(r["trace"]["empty_answer"] for r in recs)
    rep["mean_evidence_tokens"] = round(sum(r["trace"]["evidence_tokens"] for r in recs) / 1005)

    # paired comparisons
    paper = {r["question_id"]: r["paper_id"] for r in scores}
    load = lambda c: {r["question_id"]: r["answer_f1"] for r in rj(QLORA / c / f"scores_{c}_dev.jsonl")}
    human, u1 = load("human"), load("utility")
    q_all = sorted(ref_ids)
    rep["paired"] = {f"tau{args.tau} - human": boot(q_all, af, human, paper),
                     f"tau{args.tau} - tau1.0": boot(q_all, af, u1, paper)}
    oids = json.load(open("outputs/c/oracle-first-eligible-dev-ids.json"))["question_ids"]
    rep["oracle793"] = {"tau": round(100 * sum(af[q] for q in oids) / 793, 2),
                        f"tau{args.tau} - human": boot(oids, af, human, paper)}
    saved = d / "human_vs_utility.json"
    if saved.exists():
        s = json.load(open(saved))
        rep["remote_human_vs_utility"] = s["bootstrap"]
        check(abs(s["bootstrap"]["difference_f1_points"] - rep["paired"][f"tau{args.tau} - human"]["diff"]) < 0.01,
              "remote human_vs_utility.json difference disagrees")
    else:
        warn.append("human_vs_utility.json missing in run dir")

    # A's RQ1 grouping with this tau as the utility column
    if args.a_code:
        with tempfile.TemporaryDirectory() as tmp:
            for c in ["question-only", "full4k", "full16k", "bm25", "human"]:
                os.symlink((QLORA / c).resolve(), Path(tmp) / c)
            os.symlink(d.resolve(), Path(tmp) / "utility")
            outj = Path(tmp) / "rq1.json"
            subprocess.run([sys.executable, "-I", str(args.a_code / "code/analysis_rq1.py"), "--run_dir", tmp,
                            "--data_dir", "data/processed", "--out", str(outj)], check=True, capture_output=True)
            g = json.load(open(outj))
            rep["rq1_groups_utility"] = {k: v["utility"] for k, v in g["groups"].items()}
            rep["rq1_utility_minus_human"] = {k: v for k, v in g["contrasts"].items() if k.startswith("utility")}

    rep["hard_failures"], rep["warnings"] = fail, warn
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=1, ensure_ascii=False))
    print(json.dumps(rep, indent=1, ensure_ascii=False))
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
