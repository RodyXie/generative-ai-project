"""Official QASPER aggregates plus consistent per-question scores (0–1)."""
import argparse
import json
import math
from pathlib import Path

from common import read_jsonl, write_jsonl
from third_party.qasper_evaluator import (
    evaluate, get_answers_and_evidence, paragraph_f1_score, token_f1_score,
)


def evaluate_predictions(raw_gold, rows, condition, allow_missing=False):
    gold = get_answers_and_evidence(raw_gold, text_evidence_only=False)
    if not gold or any(not refs for refs in gold.values()):
        raise ValueError('Gold must contain questions with reference answers.')
    predicted = {}
    for row in rows:
        qid = row['question_id']
        if qid not in gold or qid in predicted:
            raise ValueError(f'Unknown or duplicate question_id: {qid}')
        answer, evidence = row['predicted_answer'], row['predicted_evidence']
        if not isinstance(answer, str) or not isinstance(evidence, list) or any(
                not isinstance(e, str) for e in evidence):
            raise ValueError(f'Invalid answer/evidence types: {qid}')
        if len(evidence) != len(set(evidence)):
            raise ValueError(f'Duplicate predicted evidence: {qid}')
        predicted[qid] = {'answer': answer, 'evidence': evidence}
    missing = set(gold) - set(predicted)
    if missing and not allow_missing:
        raise ValueError(f'{len(missing)} missing predictions. Use --allow-missing only for diagnostics.')
    paper_ids = {qa['question_id']: pid for pid, paper in raw_gold.items() for qa in paper['qas']}
    scores = []
    for qid, refs in gold.items():
        if qid not in predicted:
            answer_f1, evidence_f1, answer_type = 0.0, 0.0, None
        else:
            pred = predicted[qid]
            # max preserves the first reference on ties, like the official stable sort.
            best = max(refs, key=lambda r: token_f1_score(pred['answer'], r['answer']))
            answer_f1 = token_f1_score(pred['answer'], best['answer'])
            answer_type = best['type']
            # Official evidence F1 independently takes its best reference.
            evidence_f1 = max(paragraph_f1_score(pred['evidence'], r['evidence']) for r in refs)
        scores.append({'question_id': qid, 'paper_id': paper_ids[qid], 'condition': condition,
                       'answer_f1': answer_f1, 'answer_type': answer_type,
                       'evidence_f1': evidence_f1, 'missing': qid in missing})
    result = evaluate(gold, predicted)
    mean = lambda values: sum(values) / len(values) if values else 0.0
    for field, key in [('answer_f1', 'Answer F1'), ('evidence_f1', 'Evidence F1')]:
        if not math.isclose(mean([s[field] for s in scores]), result[key], abs_tol=1e-12):
            raise AssertionError(f'Per-question {field} disagrees with the official evaluator.')
    for kind, official in result['Answer F1 by type'].items():
        if not math.isclose(mean([s['answer_f1'] for s in scores if s['answer_type'] == kind]),
                            official, abs_tol=1e-12):
            raise AssertionError(f'Per-type F1 disagrees: {kind}')
    return result, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gold', type=Path, default=Path('data/raw/qasper-dev-v0.3.json'))
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--condition', required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--allow-missing', action='store_true')
    parser.add_argument('--split', choices=('dev', 'test'), default='dev')
    parser.add_argument('--final-test', action='store_true',
                        help='Required with --split test: confirms this scores the single frozen test run.')
    args = parser.parse_args()
    gold_is_test = 'test' in args.gold.name.lower()
    if args.split == 'dev':
        if gold_is_test:
            parser.error('This development command does not evaluate the held-out test set.')
        if args.final_test:
            parser.error('--final-test applies only to --split test.')
    else:
        if not args.final_test:
            parser.error('--split test requires --final-test.')
        if not gold_is_test:
            parser.error('--split test must be scored against the test gold file.')
        if args.allow_missing:
            parser.error('--allow-missing is refused for the test run.')
    result, scores = evaluate_predictions(json.loads(args.gold.read_text()),
        read_jsonl(args.predictions), args.condition, args.allow_missing)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_dir / f'scores_{args.condition}_{args.split}.jsonl', scores)
    report = {'condition': args.condition, 'split': args.split, 'score_scale': '0-1',
              'num_questions': len(scores), 'official': result,
              'answer_type_counts': {kind: sum(s['answer_type'] == kind for s in scores)
                                     for kind in result['Answer F1 by type']},
              'per_question_matches_official': True}
    (args.out_dir / f'metrics_{args.condition}_{args.split}.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
