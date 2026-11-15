"""Reuse A's preprocessing on train/dev without opening the held-out test set."""
import argparse
import json
from pathlib import Path

from data_prep import process_split


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=Path('data/raw'))
    parser.add_argument('--out-dir', type=Path, default=Path('data/processed'))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split in ('train', 'dev'):
        with (args.raw_dir / f'qasper-{split}-v0.3.json').open() as stream:
            stats[split] = process_split(json.load(stream), split, args.out_dir)
        print(split, json.dumps(stats[split]))
    (args.out_dir / 'prep_stats_c_train_dev.json').write_text(
        json.dumps(stats, indent=2) + '\n')


if __name__ == '__main__':
    main()
