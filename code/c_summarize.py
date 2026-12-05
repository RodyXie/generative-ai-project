"""CSV for comparable schema-v2 runs. Subset reports require explicit --allow-subset."""
import argparse
import csv
import json
from pathlib import Path

from c_evaluate import evaluate_predictions
from common import read_jsonl, write_jsonl
from c_runtime import atomic_json, export_records, file_hash, recover_journal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, nargs='+', required=True)
    parser.add_argument('--gold', type=Path, default=Path('data/raw/qasper-dev-v0.3.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--allow-subset', action='store_true', help='Label the table pilot_subset; require identical question IDs.')
    args = parser.parse_args()
    if 'test' in args.gold.name.lower():
        parser.error('Development summary uses dev only.')
    raw = json.loads(args.gold.read_text())
    signature, question_set, summaries, conditions = None, None, [], set()
    for run_dir in args.runs:
        run = json.loads((run_dir / 'run.json').read_text())
        if run.get('schema_version') != 2 or run['status'] != 'complete' or run['split'] != 'dev':
            raise ValueError(f'Only completed schema-v2 dev runs can be summarized: {run_dir}')
        if run['is_subset'] and not args.allow_subset:
            raise ValueError('Subset runs cannot enter a full-dev baseline table. Use --allow-subset for a labeled pilot table.')
        condition = run['condition']
        if condition in conditions:
            raise ValueError(f'Duplicate condition: {condition}')
        conditions.add(condition)
        current = run['comparison_signature']
        if signature is not None and current != signature:
            raise ValueError('Runs differ in model, prompt, tokenizer, environment, generation, code, or data.')
        signature = current
        if file_hash(args.gold) != current['data_sha256']['qasper-dev-v0.3.json']:
            raise ValueError('Scoring gold differs from the gold fingerprint recorded by the generator.')
        if file_hash(run_dir / 'inputs_dev.jsonl') != run['inputs_file_sha256']:
            raise ValueError('Prepared inputs were modified.')
        prepared = read_jsonl(run_dir / 'inputs_dev.jsonl')
        ids = {item['question_id'] for item in prepared}
        if len(ids) != len(prepared) or len(ids) != run['num_questions']:
            raise ValueError('Prepared question coverage is inconsistent.')
        if question_set is not None and ids != question_set:
            raise ValueError('Runs contain different question IDs; subset comparisons must use the same pilot list.')
        question_set = ids
        data = (run_dir / 'records_dev.jsonl').read_bytes()
        if data and not data.endswith(b'\n'):
            raise ValueError('Completed run has an uncommitted journal tail; resume it first.')
        records, _ = recover_journal(run_dir / 'records_dev.jsonl', prepared)
        if len(records) != len(ids):
            raise ValueError('Journal does not cover every prepared question.')
        gold = {pid: dict(paper, qas=[qa for qa in paper['qas'] if qa['question_id'] in ids])
                for pid, paper in raw.items() if any(qa['question_id'] in ids for qa in paper['qas'])}
        full_count = sum(len(paper['qas']) for paper in raw.values())
        if not run['is_subset'] and len(ids) != full_count:
            raise ValueError('Run claims full-dev coverage but omits gold questions.')
        export_records(run_dir, condition, records)
        result, scores = evaluate_predictions(gold, [r['prediction'] for r in records], condition)
        write_jsonl(run_dir / f'scores_{condition}_dev.jsonl', scores)
        atomic_json(run_dir / f'metrics_{condition}_dev.json', result)
        summary = {'scope': 'pilot_subset' if run['is_subset'] else 'full_dev',
                   'condition': condition, 'questions': len(scores),
                   'answer_f1_percent': result['Answer F1'] * 100,
                   'evidence_f1_percent': result['Evidence F1'] * 100 if condition not in
                        ('question-only', 'full4k', 'full16k') else '',
                   'missing_predictions': result['Missing predictions'],
                   'generation_wall_seconds_all_attempts': run['generation_wall_seconds'],
                   'model_load_seconds_all_attempts': run['model_load_seconds'],
                   'successful_inference_seconds': sum(r['trace'].get('generation_seconds', 0.0) for r in records),
                   'telemetry_incomplete': run.get('telemetry_incomplete', False),
                   'gpu': current['environment']['gpu_name'],
                   'peak_allocated_gib': run['peak_allocated_bytes'] / 2**30 if 'peak_allocated_bytes' in run else '',
                   'hit_output_limit_count': sum(r['trace'].get('hit_output_limit', False) for r in records),
                   'empty_answer_count': sum(not r['prediction']['predicted_answer'] for r in records)}
        for kind, score in result['Answer F1 by type'].items():
            summary[f'{kind}_f1_percent'] = score * 100
            summary[f'{kind}_count'] = sum(s['answer_type'] == kind for s in scores)
        summaries.append(summary)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f'Saved {len(summaries)} comparable dev conditions to {args.output}')


if __name__ == '__main__':
    main()
