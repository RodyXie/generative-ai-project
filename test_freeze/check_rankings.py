"""Gate 1 of the held-out test: check A/B rankings before anything is generated.

Checks that the processed split, the human / utility / BM25 ranking files and the gold file
form one consistent input set:
  * processed candidates/questions load and pass C's preflight validation (unique paper and
    candidate ids, official caption prefix, gold evidence ids inside the candidate pool);
  * question and paper counts equal the protocol's expected counts;
  * every ranking file covers exactly the processed question set, each row names the right
    paper and method, has unique ranked ids that all exist in THIS candidate pool, at least
    min(3, pool size) ids, and (when scores are present) non-increasing scores;
  * the raw gold file's question ids equal the processed question ids;
  * the train/dev processed files still have their frozen hashes (A's preprocessing did not
    rewrite them);
  * if a producer reported the hash of the candidates file it ranked against, it matches.

It never reads answers beyond what C's preflight already validates, and it prints no answers.
Run from the project root:
  python3 test_freeze/check_rankings.py --protocol test_freeze/freeze_protocol_test.json \
      --report outputs/c/test/check_rankings.json
Add --write-hashes to print the sha256 block to paste into the protocol before sign-off.
Exit code 1 on any failure.
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from c_preflight import load_dataset, load_selections  # noqa: E402
from c_runtime import file_hash  # noqa: E402
from common import read_jsonl  # noqa: E402

METHODS = ('human', 'utility', 'bm25')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--protocol', type=Path, required=True)
    ap.add_argument('--report', type=Path)
    ap.add_argument('--methods', default='human,utility,bm25',
                    help='comma-separated subset to check now (e.g. human while the others are pending); '
                         'the frozen run always checks all three')
    ap.add_argument('--write-hashes', action='store_true',
                    help='only print the observed sha256 values (for filling a draft protocol)')
    args = ap.parse_args()
    methods = tuple(m for m in args.methods.split(',') if m)
    if set(methods) - set(METHODS):
        ap.error(f'unknown method in --methods: {set(methods) - set(METHODS)}')
    proto = json.loads(args.protocol.read_text())
    split = proto['split']
    data_dir = ROOT / proto['processed_dir']
    fails, report = [], {'protocol': str(args.protocol), 'protocol_status': proto['status'], 'split': split}

    def check(ok, msg):
        if not ok:
            fails.append(msg)
        return ok

    # processed split and gold
    papers, questions = load_dataset(data_dir, split)  # raises on structural problems
    qids = {q['question_id'] for q in questions}
    report['questions'], report['papers'] = len(qids), len(papers)
    check(len(qids) == proto['expected_questions'], f'{len(qids)} questions != expected {proto["expected_questions"]}')
    check(len(papers) == proto['expected_papers'], f'{len(papers)} papers != expected {proto["expected_papers"]}')
    observed = {
        f'candidates_{split}.jsonl': file_hash(data_dir / f'candidates_{split}.jsonl'),
        f'questions_{split}.jsonl': file_hash(data_dir / f'questions_{split}.jsonl'),
    }
    gold_path = ROOT / proto['gold']['path']
    observed['gold'] = file_hash(gold_path)
    raw = json.loads(gold_path.read_text())
    raw_ids = [qa['question_id'] for paper in raw.values() for qa in paper['qas']]
    check(len(raw_ids) == len(set(raw_ids)) and set(raw_ids) == qids, 'gold question ids differ from processed questions')
    check(set(raw) == set(papers), 'gold paper ids differ from processed candidates')

    # rankings
    observed['selections'] = {}
    report['methods_checked'] = list(methods)
    if set(methods) != set(METHODS):
        report.setdefault('notes', []).append(f'partial check: only {list(methods)}; not a substitute for the full gate')
    for method in methods:
        spec = proto['selections'][method]
        path = ROOT / spec['path']
        try:
            sel = load_selections(path, papers, questions, method)
        except ValueError as exc:
            check(False, f'{method}: {exc}')
            continue
        rows = read_jsonl(path)
        check(len(rows) == len(sel) == len(qids), f'{method}: {len(rows)} rows for {len(qids)} questions')
        bad_scores = 0
        for r in rows:
            s = r.get('scores')
            if s is not None and (len(s) != len(r['ranked_ids']) or any(a < b for a, b in zip(s, s[1:]))):
                bad_scores += 1
        check(bad_scores == 0, f'{method}: {bad_scores} rows with scores not aligned/non-increasing')
        observed['selections'][method] = file_hash(path)
        reported = spec.get('candidates_sha256_reported')
        if reported:
            check(reported == observed[f'candidates_{split}.jsonl'],
                  f'{method}: producer ranked a different candidates file ({reported[:12]}…)')
        else:
            report.setdefault('notes', []).append(f'{method}: producer did not report the candidates hash it used')

    # frozen train/dev processed files must be untouched
    for name, expected in proto.get('train_dev_processed_sha256', {}).items():
        path = data_dir / name
        check(path.exists() and file_hash(path) == expected, f'{name} changed or missing (A preprocessing rewrote it?)')

    report['observed_sha256'] = observed
    if args.write_hashes:
        print(json.dumps(observed, indent=1))
    # compare against protocol hashes when they are filled in
    if proto['status'] == 'frozen':
        exp = proto['processed_sha256']
        for name in (f'candidates_{split}.jsonl', f'questions_{split}.jsonl'):
            check(exp.get(name) == observed[name], f'{name} hash differs from the frozen protocol')
        check(proto['gold']['sha256'] == observed['gold'], 'gold hash differs from the frozen protocol')
        for method in methods:
            check(proto['selections'][method].get('sha256') == observed['selections'].get(method),
                  f'{method} ranking hash differs from the frozen protocol')
    else:
        report.setdefault('notes', []).append('protocol is not frozen: hashes observed but not enforced')
    report['failures'] = fails
    report['passed'] = not fails
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=1) + '\n')
    print(json.dumps({k: report[k] for k in ('split', 'questions', 'papers', 'passed', 'failures')}, indent=1))
    sys.exit(0 if not fails else 1)


if __name__ == '__main__':
    main()
