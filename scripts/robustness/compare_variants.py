"""Robustness checks A/B/C (dev only): paired paper-cluster bootstrap between any two score files.

Same method as scripts/compare_utility_dev.py (4,000 resamples, seed 20261116, papers kept whole),
generalized to arbitrary pairs so each variant can be compared with human and with the original
tau=0.1 selector. Usage: compare_variants.py --pair NAME=BASE.jsonl:OTHER.jsonl ... --out result.json
"""
import argparse, collections, json, random
from pathlib import Path


def load(path):
    rows = {r["question_id"]: r for r in map(json.loads, Path(path).read_text().splitlines())}
    assert len(rows) == 1005 and not any(r["missing"] for r in rows.values()), path
    return rows


def contrast(base, other, resamples=4000, seed=20261116):
    a, b = load(base), load(other)
    assert a.keys() == b.keys()
    groups = collections.defaultdict(list)
    for q in a:
        assert a[q]["paper_id"] == b[q]["paper_id"]
        groups[a[q]["paper_id"]].append(b[q]["answer_f1"] - a[q]["answer_f1"])
    sums = [(len(d), sum(d)) for d in groups.values()]
    rng = random.Random(seed)
    draws = sorted(100 * sum(t for _, t in s) / sum(n for n, _ in s)
                   for s in (rng.choices(sums, k=len(sums)) for _ in range(resamples)))
    q = lambda p: draws[int((len(draws) - 1) * p)] + (draws[min(int((len(draws) - 1) * p) + 1, len(draws) - 1)]
                                                    - draws[int((len(draws) - 1) * p)]) * ((len(draws) - 1) * p % 1)
    mean = lambda rows, k: 100 * sum(r[k] for r in rows.values()) / len(rows)
    return {"base": str(base), "other": str(other),
            "answer_f1": [mean(a, "answer_f1"), mean(b, "answer_f1")],
            "evidence_f1": [mean(a, "evidence_f1"), mean(b, "evidence_f1")],
            "difference": mean(b, "answer_f1") - mean(a, "answer_f1"), "ci95": [q(.025), q(.975)],
            "identical_answers": sum(a[k]["answer_f1"] == b[k]["answer_f1"] for k in a)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pair", action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    res = {}
    for p in args.pair:
        name, files = p.split("=", 1)
        base, other = files.split(":")
        res[name] = contrast(base, other)
        r = res[name]
        print(f"{name:28s} {r['difference']:+.2f} [{r['ci95'][0]:+.2f}, {r['ci95'][1]:+.2f}]  "
              f"AnsF1 {r['answer_f1'][1]:.2f}  EvF1 {r['evidence_f1'][1]:.2f}")
    args.out.write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
