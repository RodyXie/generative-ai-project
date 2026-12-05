"""Validate A/B/C data handoffs without loading a tokenizer or model."""
import argparse
import json
from pathlib import Path

from common import read_jsonl
from c_runtime import atomic_json, file_hash


SPLITS = ('dev', 'test')


def load_dataset(data_dir, split='dev'):
    if split not in SPLITS:
        raise ValueError(f'Unknown split: {split}')
    paper_rows = read_jsonl(Path(data_dir) / f'candidates_{split}.jsonl')
    questions = read_jsonl(Path(data_dir) / f'questions_{split}.jsonl')
    papers = {}
    seen = set()
    for paper in paper_rows:
        pid = paper['paper_id']
        if pid in papers:
            raise ValueError(f'Duplicate paper: {pid}')
        papers[pid] = paper
        for candidate in paper['candidates']:
            cid = candidate['id']
            if cid in seen or not cid.startswith(pid + '::'):
                raise ValueError(f'Duplicate/cross-paper candidate: {cid}')
            seen.add(cid)
            if candidate['type'] not in ('paragraph', 'caption') or not isinstance(candidate['order'], int):
                raise ValueError(f'Invalid candidate type/order: {cid}')
            if not isinstance(candidate['text'], str) or not isinstance(candidate['eval_string'], str):
                raise ValueError(f'Invalid evidence strings: {cid}')
            expected = ('FLOAT SELECTED: ' if candidate['type'] == 'caption' else '') + candidate['text']
            if candidate['eval_string'] != expected:
                raise ValueError(f'eval_string does not preserve the official text/prefix: {cid}')
    if not questions or len({q['question_id'] for q in questions}) != len(questions):
        raise ValueError('No questions or duplicate question IDs.')
    for q in questions:
        if q['paper_id'] not in papers:
            raise ValueError(f'Unknown question paper: {q["question_id"]}')
        ids = {c['id'] for c in papers[q['paper_id']]['candidates']}
        for ref in q['references']:
            if set(ref['evidence_ids']) - ids:
                raise ValueError(f'Unknown gold evidence IDs: {q["question_id"]}')
    return papers, questions


def load_selections(path, papers, questions, method):
    rows = read_jsonl(path)
    selections = {}
    qmap = {q['question_id']: q for q in questions}
    for row in rows:
        qid = row['question_id']
        if qid in selections or qid not in qmap:
            raise ValueError(f'Duplicate/unknown selected question: {qid}')
        if row['paper_id'] != qmap[qid]['paper_id'] or row.get('method') != method:
            raise ValueError(f'Selection paper/method mismatch: {qid}')
        ranked = row['ranked_ids']
        ids = {c['id'] for c in papers[row['paper_id']]['candidates']}
        if len(ranked) != len(set(ranked)) or set(ranked) - ids:
            raise ValueError(f'Duplicate/cross-paper/unknown ranked IDs: {qid}')
        if len(ranked) < min(3, len(ids)):
            raise ValueError(f'Fewer than top-3 candidates: {qid}')
        selections[qid] = row
    if set(selections) != set(qmap):
        raise ValueError(f'Selection coverage mismatch: {len(set(qmap) - set(selections))} missing questions.')
    return selections


def select_questions(questions, path, source_path=None):
    if path is None:
        return questions
    document = json.loads(Path(path).read_text())
    if isinstance(document, dict) and source_path is not None and 'source_questions_sha256' in document:
        if document['source_questions_sha256'] != file_hash(source_path):
            raise ValueError('Pilot list belongs to a different processed dev dataset.')
    ids = document['question_ids'] if isinstance(document, dict) else document
    if not isinstance(ids, list) or not ids or any(not isinstance(qid, str) for qid in ids) or len(ids) != len(set(ids)):
        raise ValueError('Question IDs must be a nonempty unique list of strings.')
    lookup = {q['question_id']: q for q in questions}
    if set(ids) - set(lookup):
        raise ValueError('Pilot list contains unknown question IDs.')
    return [lookup[qid] for qid in ids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/processed'))
    parser.add_argument('--selections', type=Path)
    parser.add_argument('--method', choices=['bm25', 'human', 'utility'])
    parser.add_argument('--output', type=Path)
    parser.add_argument('--split', choices=SPLITS, default='dev')
    args = parser.parse_args()
    if bool(args.selections) != bool(args.method):
        parser.error('Pass --selections and --method together.')
    papers, questions = load_dataset(args.data_dir, args.split)
    report = {'status': 'passed', 'split': args.split, 'papers': len(papers), 'questions': len(questions),
              'questions_with_float_evidence': sum(q['has_float_evidence'] for q in questions),
              'candidate_sha256': file_hash(args.data_dir / f'candidates_{args.split}.jsonl'),
              'question_sha256': file_hash(args.data_dir / f'questions_{args.split}.jsonl')}
    if args.selections:
        selections = load_selections(args.selections, papers, questions, args.method)
        report['selection'] = {'method': args.method, 'questions': len(selections),
                               'sha256': file_hash(args.selections)}
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
