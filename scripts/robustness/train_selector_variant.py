"""Robustness checks A/B/C (dev only): run code/train_selector.py unchanged, optionally with
human-style candidate sampling.

Without --human-targets this is exactly train_selector.py (A: retrain control; C: multi-reference
targets). With --human-targets (B), every training question samples the same 64 candidates the
human selector saw: its human-positive candidates plus random others drawn with the same seed and
order, and the utility target is renormalized over that subset. Rows are reordered to match the
human targets file so the random draws line up.
"""
import sys

sys.path.insert(0, "code")
import train_selector as ts  # noqa: E402


class Targets(dict):
    human_pos = frozenset()


def main():
    argv = sys.argv[1:]
    human_path = None
    if "--human-targets" in argv:
        i = argv.index("--human-targets")
        human_path = argv[i + 1]
        del argv[i:i + 2]
    sys.argv = [sys.argv[0]] + argv
    if human_path:
        human = ts.read_jsonl(human_path)
        orig_read = ts.read_jsonl

        def read_jsonl(path):
            rows = {r["question_id"]: r for r in orig_read(path)}
            assert set(rows) == {h["question_id"] for h in human}, "question sets differ"
            out = []
            for h in human:
                t = Targets(rows[h["question_id"]]["targets"])
                t.human_pos = frozenset(k for k, v in h["targets"].items() if v > 0)
                out.append({**rows[h["question_id"]], "targets": t})
            return out

        def sample_candidates(cands, targets, max_cands, rng):
            pos = [c for c in cands if c["id"] in targets.human_pos]
            neg = [c for c in cands if c["id"] not in targets.human_pos]
            if max_cands and len(pos) + len(neg) > max_cands:
                neg = rng.sample(neg, max(0, max_cands - len(pos)))
            chosen = pos + neg
            t = ts.torch.tensor([targets.get(c["id"], 0.0) for c in chosen], dtype=ts.torch.float)
            return chosen, t / t.sum()

        ts.read_jsonl = read_jsonl
        ts.sample_candidates = sample_candidates
    ts.main()


if __name__ == "__main__":
    main()
