"""Gold-answer round trip: validate official CLI and per-question scores on dev."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from common import write_jsonl
from c_evaluate import evaluate_predictions
from third_party.qasper_evaluator import get_answers_and_evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gold', type=Path, default=Path('data/raw/qasper-dev-v0.3.json'))
    parser.add_argument('--out-dir', type=Path, default=Path('outputs/c/selftest'))
    args = parser.parse_args()
    if 'test' in args.gold.name.lower():
        parser.error('Self-test uses dev, never the held-out test set.')
    raw = json.loads(args.gold.read_text())
    gold = get_answers_and_evidence(raw, False)
    rows = [{'question_id': qid, 'predicted_answer': refs[0]['answer'],
             'predicted_evidence': refs[0]['evidence']} for qid, refs in gold.items()]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    predictions = args.out_dir / 'predictions_gold_answers_dev.jsonl'
    write_jsonl(predictions, rows)
    result, scores = evaluate_predictions(raw, rows, 'gold-answer-selftest')
    process = subprocess.run([sys.executable, str(Path(__file__).parent / 'third_party/qasper_evaluator.py'),
        '--gold', str(args.gold), '--predictions', str(predictions)], check=True, text=True, capture_output=True)
    cli_result = json.loads(process.stdout)
    assert result == cli_result, (result, cli_result)
    assert result['Missing predictions'] == 0
    # Even a perfect string has zero token F1 if its normalized tokens are empty.
    expected_zero = [s['question_id'] for s in scores if s['answer_f1'] == 0]
    assert all(s['answer_f1'] in (0.0, 1.0) and s['evidence_f1'] == 1.0 for s in scores)
    write_jsonl(args.out_dir / 'scores_gold_answers_dev.jsonl', scores)
    report = {'kind': 'evaluation plumbing self-test, NOT a model baseline',
              'num_questions': len(rows), 'official': result, 'cli_exact_match': True,
              'zero_token_gold_questions': expected_zero, 'score_scale': '0-1'}
    (args.out_dir / 'selftest.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
