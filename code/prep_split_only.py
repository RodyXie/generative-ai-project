"""Process ONE QASPER split with data_prep.process_split, without touching the others.

data_prep.py's main rewrites train, dev and test together. This entry point runs only the
requested split into --out_dir, and checks that the train/dev files in --data_dir have the
expected SHA-256 before and after (so they are provably not rewritten).

Usage (from the project root):
  python code/prep_split_only.py --split test --out_dir /tmp/prep_test
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from data_prep import process_split  # noqa: E402

EXPECTED = {  # train/dev processed files used for every development result
    "candidates_train.jsonl": "46fdec4ab0092e9f858014052bb4f106f9aade0129f2372fcf3b90ed67990a8f",
    "questions_train.jsonl": "678d4090d219c8c8b4b1616a25a666365c87c572e85fb707ba1afdc2a25e4e50",
    "candidates_dev.jsonl": "7a5420f6cd1eaec1b0587696290d8210725733ea4385aa86790661f2ee53f6f7",
    "questions_dev.jsonl": "ce4538f24335bd566e3a318ff83f6489a155311b63841fb88e5f6a4ae57f5917",
}
RAW_SHA = {"test": "6e29ad410e6e39aa1936017fb965b30a20eb2e7751997f55b97c9d281aa884e5"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_train_dev(data_dir):
    for name, want in EXPECTED.items():
        got = sha256(Path(data_dir) / name)
        assert got == want, f"{name}: {got} != expected {want}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", required=True, choices=["train", "dev", "test"])
    ap.add_argument("--raw_dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()

    check_train_dev(args.data_dir)
    raw = args.raw_dir / f"qasper-{args.split}-v0.3.json"
    if args.split in RAW_SHA:
        assert sha256(raw) == RAW_SHA[args.split], f"{raw}: unexpected SHA-256"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats = process_split(json.load(open(raw)), args.split, args.out_dir)
    check_train_dev(args.data_dir)

    report = {"split": args.split, "raw_sha256": sha256(raw), "stats": stats,
              "outputs": {n: sha256(args.out_dir / n) for n in
                          (f"candidates_{args.split}.jsonl", f"questions_{args.split}.jsonl")},
              "train_dev_unchanged": True}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
