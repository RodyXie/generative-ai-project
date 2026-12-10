"""Robustness check C (dev only): average per-reference utility targets.

For each train question, target = mean over its eligible references j of softmax(u_j / tau).
Questions with one eligible reference keep the committed tau=0.1 target unchanged. For
multi-reference questions, the first reference's distribution is the committed target, and
the others come from score_extra_references.py. Also reports how closely the rescored first
reference reproduces the committed target.
"""
import argparse, json, math
from pathlib import Path


def softmax(u, tau):
    m = max(u.values())
    w = {k: math.exp((v - m) / tau) for k, v in u.items()}
    s = sum(w.values())
    return {k: v / s for k, v in w.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--targets", type=Path, required=True, help="committed tau=0.1 targets")
    ap.add_argument("--extra", type=Path, required=True, help="output of score_extra_references.py")
    ap.add_argument("--tau", type=float, default=0.1)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()

    extra = {}
    for line in open(args.extra):
        r = json.loads(line)
        extra.setdefault(r["question_id"], []).append(r)
    rows = [json.loads(l) for l in open(args.targets)]
    changed, l1, repro = 0, [], []
    with open(args.out, "w") as f:
        for row in rows:
            refs = sorted(extra.get(row["question_id"], []), key=lambda r: r["reference_rank"])
            if refs:
                first = row["targets"]
                re_first = softmax(refs[0]["utility"], args.tau)
                repro.append(sum(abs(first[k] - re_first[k]) for k in first))
                dists = [first] + [softmax(r["utility"], args.tau) for r in refs[1:]]
                new = {k: sum(d[k] for d in dists) / len(dists) for k in first}
                l1.append(sum(abs(new[k] - first[k]) for k in first))
                row = {**row, "targets": new, "n_references": len(dists)}
                changed += 1
            f.write(json.dumps(row) + "\n")
    report = {"questions": len(rows), "changed": changed,
              "mean_l1_change_on_changed": sum(l1) / max(len(l1), 1),
              "first_reference_rescore_l1_mean": sum(repro) / max(len(repro), 1),
              "first_reference_rescore_l1_max": max(repro, default=0.0)}
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
