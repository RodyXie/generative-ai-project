"""Select a fixed, reproducible dev QA pilot, shared across experimental conditions."""
import argparse
from collections import Counter
import hashlib
from pathlib import Path

from c_preflight import load_dataset
from c_runtime import atomic_json, file_hash


def make_pilot(questions, size=32, seed=42):
    if size < 8 or size > len(questions):
        raise ValueError('Pilot size must be between 8 and the number of dev questions.')
    kinds = ['extractive', 'abstractive', 'boolean', 'none']
    # Group by the first gold reference, independently of any model prediction.
    groups = {kind: [q for q in questions if q['references'][0]['type'] == kind] for kind in kinds}
    if any(not group for group in groups.values()):
        raise ValueError('Pilot requires all four gold-reference answer types.')
    rank = lambda q: hashlib.sha256(f'{seed}:{q["question_id"]}'.encode()).hexdigest()
    pools = {}
    for kind, group in groups.items():
        ordered = sorted(group, key=rank)
        if kind == 'boolean':
            # Deliberately include both Yes and No, where available.
            yes = [q for q in ordered if q['references'][0]['answer'] == 'Yes']
            no = [q for q in ordered if q['references'][0]['answer'] == 'No']
            ordered = []
            while yes or no:
                for bucket in [yes, no]:
                    if bucket:
                        ordered.append(bucket.pop(0))
        else:
            # Include a caption-evidence example in each eligible group where possible.
            floats = [q for q in ordered if q['has_float_evidence']]
            if floats:
                first = floats[0]
                ordered = [first] + [q for q in ordered if q['question_id'] != first['question_id']]
        pools[kind] = ordered
    selected = []
    while len(selected) < size:
        for kind in kinds:
            if pools[kind] and len(selected) < size:
                selected.append(pools[kind].pop(0))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/processed'))
    parser.add_argument('--size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=Path('data/processed/c_pilot_dev.json'))
    args = parser.parse_args()
    _, questions = load_dataset(args.data_dir)
    selected = make_pilot(questions, args.size, args.seed)
    document = {'schema_version': 1, 'split': 'dev', 'purpose': 'format and execution QA, not representative benchmark results',
                'seed': args.seed, 'grouping': 'type of first gold reference; fixed before model predictions',
                'source_questions_sha256': file_hash(args.data_dir / 'questions_dev.jsonl'),
                'question_ids': [q['question_id'] for q in selected],
                'answer_type_counts': dict(Counter(q['references'][0]['type'] for q in selected)),
                'boolean_answer_counts': dict(Counter(q['references'][0]['answer'] for q in selected if q['references'][0]['type'] == 'boolean')),
                'questions_with_float_evidence': sum(q['has_float_evidence'] for q in selected)}
    if args.output.exists():
        import json
        if json.loads(args.output.read_text()) != document:
            raise ValueError('Pilot list exists with different content; use a new output path.')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output, document)
    print(f'Saved {len(selected)} fixed dev question IDs to {args.output}')


if __name__ == '__main__':
    main()
