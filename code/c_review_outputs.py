"""Export a completed dev run for human output checks; no additional inference."""
import argparse
import csv
import json
from pathlib import Path

from c_evaluate import evaluate_predictions
from common import read_jsonl
from c_runtime import atomic_json, file_hash, recover_journal
from third_party.qasper_evaluator import get_answers_and_evidence


def spreadsheet_text(value):
    """Neutralize formula-like untrusted CSV text; canonical JSON stays unchanged."""
    if isinstance(value, str) and (value.startswith(('\t', '\r', '\n')) or
                                  value.lstrip().startswith(('=', '+', '-', '@'))):
        return "'" + value
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    args = parser.parse_args()
    run = json.loads((args.run_dir / 'run.json').read_text())
    if run.get('schema_version') != 2 or run['status'] != 'complete' or run['split'] != 'dev':
        raise ValueError('Review requires a completed schema-v2 dev run.')
    for name, key in [('inputs_dev.jsonl', 'inputs_file_sha256'),
                       ('gold_subset_dev.json', 'gold_subset_file_sha256')]:
        if file_hash(args.run_dir / name) != run[key]:
            raise ValueError(f'{name} was modified.')
    journal = args.run_dir / 'records_dev.jsonl'
    if not journal.read_bytes().endswith(b'\n'):
        raise ValueError('Uncommitted record tail; resume before reviewing.')
    prepared = read_jsonl(args.run_dir / 'inputs_dev.jsonl')
    records, _ = recover_journal(journal, prepared)
    if len(records) != len(prepared):
        raise ValueError('Missing generation records.')
    raw = json.loads((args.run_dir / 'gold_subset_dev.json').read_text())
    gold = get_answers_and_evidence(raw, False)
    questions = {q['question_id']: q['question'] for paper in raw.values() for q in paper['qas']}
    _, scores = evaluate_predictions(raw, [r['prediction'] for r in records], run['condition'])
    score_map = {s['question_id']: s for s in scores}
    rows = []
    for item, record in zip(prepared, records):
        qid = item['question_id']
        answer, trace = record['prediction']['predicted_answer'], record['trace']
        first_type = gold[qid][0]['type']
        rows.append({'question_id': qid, 'question': questions[qid],
            'first_gold_type_for_fixed_QA_group': first_type,
            'reference_answers': json.dumps([r['answer'] for r in gold[qid]], ensure_ascii=False),
            'raw_answer': trace['raw_answer'], 'normalized_answer': answer,
            'answer_f1': score_map[qid]['answer_f1'],
            'official_best_reference_type': score_map[qid]['answer_type'],
            'has_float_evidence': item['has_float_evidence'],
            'prompt_tokens': item['prompt_tokens'], 'output_tokens': trace['output_tokens'],
            'hit_output_limit': trace['hit_output_limit'], 'empty_answer': not answer,
            'short_answer_format_flag': first_type in ('boolean', 'none') and answer not in ('Yes', 'No', 'Unanswerable')})
    with (args.run_dir / 'review_dev.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows({key: spreadsheet_text(value) for key, value in row.items()} for row in rows)
    report = {'purpose': 'human QA flags, not model validation or a substitute for manual review',
              'questions': len(rows), 'scope': 'pilot_subset' if run['is_subset'] else 'full_dev',
              'hit_output_limit': sum(r['hit_output_limit'] for r in rows),
              'empty_answers': sum(r['empty_answer'] for r in rows),
              'short_answer_format_flags': sum(r['short_answer_format_flag'] for r in rows),
              'human_review_completed': False}
    atomic_json(args.run_dir / 'review_flags_dev.json', report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
