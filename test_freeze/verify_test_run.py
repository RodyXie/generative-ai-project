"""Gate 2 of the held-out test: verify the six finished runs and compute the pre-registered contrasts.

For every condition in the protocol (question-only, full4k, full16k, bm25, human, utility):
  * run.json is complete, on the protocol's split, not a subset, with the expected question count;
  * the frozen generator identity (model, revision, dtype, tokenizer, prompt, decoding, adapter
    files) equals the protocol and is identical across all six runs;
  * data hashes (candidates, questions, gold) and code hashes equal the protocol and each other;
  * selection_sha256 equals the protocol's ranking hash (selector conditions) or is empty;
  * records cover every question once; selector runs used exactly the top-3 of their ranking;
    full/question-only runs used no ranked candidates; empty answers and 128-token cap hits counted;
  * the saved scores are re-created byte-for-byte by the frozen c_evaluate.py.
Then it computes every contrast listed in the protocol with the same paired paper-cluster
percentile bootstrap as scripts/compare_utility_dev.py (and checks the primary contrast against
that script's own output), and applies the protocol's decision rule to the primary contrast.

Run from the project root:
  python3 test_freeze/verify_test_run.py --protocol test_freeze/freeze_protocol_test.json \
      --root outputs/c/test --out outputs/c/test/verify_test_run.json
Exit code 1 on any failed check. A failed check means the result does not enter any table.
"""
import argparse
import collections
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
sys.path.insert(0, str(ROOT / 'scripts'))
from c_runtime import file_hash  # noqa: E402
import compare_utility_dev  # noqa: E402

SELECTOR_CONDITIONS = ('bm25', 'human', 'utility')
IDENTITY_KEYS = ('model', 'revision', 'dtype', 'prompt_sha256', 'generation', 'adapter_sha256')


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def bootstrap(a_rows, b_rows, resamples, seed):
    """Same algorithm as scripts/compare_utility_dev.py: resample papers, keep their questions."""
    groups = collections.defaultdict(list)
    for qid, a in a_rows.items():
        b = b_rows[qid]
        if a['paper_id'] != b['paper_id']:
            raise ValueError('paper ids differ')
        groups[a['paper_id']].append(a['answer_f1'] - b['answer_f1'])
    sums = [(len(d), sum(d)) for d in groups.values()]
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        sel = rng.choices(sums, k=len(sums))
        draws.append(100 * sum(t for _, t in sel) / sum(n for n, _ in sel))
    draws.sort()

    def q(p):
        pos = (len(draws) - 1) * p
        lo = int(pos)
        hi = min(lo + 1, len(draws) - 1)
        return draws[lo] + (draws[hi] - draws[lo]) * (pos - lo)
    diff = 100 * sum(a_rows[k]['answer_f1'] - b_rows[k]['answer_f1'] for k in a_rows) / len(a_rows)
    return {'difference_f1_points': diff, 'ci95_f1_points': [q(.025), q(.975)], 'papers': len(groups)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--protocol', type=Path, required=True)
    ap.add_argument('--root', type=Path, required=True, help='directory holding one subdirectory per condition')
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    proto = json.loads(args.protocol.read_text())
    split, n_q = proto['split'], proto['expected_questions']
    gen = proto['generator']
    fails, report = [], {'protocol': str(args.protocol), 'protocol_status': proto['status'], 'split': split,
                         'conditions': {}}

    def check(ok, msg):
        if not ok:
            fails.append(msg)
        return ok

    if split == 'test':
        check(proto['status'] == 'frozen', 'protocol is not frozen; test results cannot be accepted')
    processed = proto.get('processed_sha256', {})
    expected_data = {f'candidates_{split}.jsonl': processed.get(f'candidates_{split}.jsonl'),
                     f'questions_{split}.jsonl': processed.get(f'questions_{split}.jsonl'),
                     Path(proto['gold']['path']).name: proto['gold'].get('sha256')}
    check(all(expected_data.values()), f'protocol is missing processed/gold hashes for split {split}')
    selections = {m: ROOT / proto['selections'][m]['path'] for m in SELECTOR_CONDITIONS}
    top3 = {}
    for m, p in selections.items():
        try:
            top3[m] = {r['question_id']: set(r['ranked_ids'][:proto['k']]) for r in rj(p)}
        except (OSError, KeyError, json.JSONDecodeError) as exc:
            check(False, f'{m}: cannot read ranking file: {type(exc).__name__}: {exc}')
            top3[m] = {}
    scores, tokenizers, gold_subsets, qset = {}, {}, {}, None

    def verify_condition(cond):
        nonlocal qset
        d = args.root / cond
        info = report['conditions'].setdefault(cond, {})
        if not check((d / 'run.json').exists(), f'{cond}: run.json missing'):
            return
        run = json.loads((d / 'run.json').read_text())
        comp = run['resume_contract']['comparison']
        check(run['status'] == 'complete', f'{cond}: status {run["status"]}')
        check(run.get('split') == split, f'{cond}: split {run.get("split")} != {split}')
        check(run['completed_questions'] == run['num_questions'] == n_q, f'{cond}: question count')
        check(not run['is_subset'], f'{cond}: run is a subset')
        check(run['condition'] == cond, f'{cond}: run.json condition is {run["condition"]}')
        for key in IDENTITY_KEYS:
            check(comp.get(key) == gen[key], f'{cond}: generator identity differs: {key}')
        check(comp.get('data_sha256') == expected_data, f'{cond}: data hashes differ from protocol')
        check(comp.get('code_sha256') == proto['code_sha256'], f'{cond}: code hashes differ from protocol')
        check('retrieval_k' not in comp, f'{cond}: k is not 3')
        if split != 'dev':
            check(comp.get('split') == split, f'{cond}: comparison signature lacks split')
        tokenizers[cond] = json.dumps(comp.get('tokenizer'), sort_keys=True)
        sel_hash = run['resume_contract'].get('selection_sha256')
        if cond in SELECTOR_CONDITIONS:
            check(sel_hash == proto['selections'][cond]['sha256'], f'{cond}: ranking hash differs from protocol')
        else:
            check(sel_hash is None, f'{cond}: unexpected ranking file')
        gold_subsets[cond] = file_hash(d / f'gold_subset_{split}.json')

        recs = rj(d / f'records_{split}.jsonl')
        ids = [r['question_id'] for r in recs]
        check(len(ids) == len(set(ids)) == n_q, f'{cond}: records not {n_q} unique questions')
        if qset is None:
            qset = set(ids)
        check(set(ids) == qset, f'{cond}: question set differs from other conditions')
        if cond in SELECTOR_CONDITIONS:
            bad = sum(set(r['trace']['candidate_ids']) != top3[cond].get(r['question_id']) for r in recs)
            check(bad == 0, f'{cond}: {bad} questions did not use the top-{proto["k"]} of the ranking')
        else:
            check(all(not r['trace']['candidate_ids'] for r in recs), f'{cond}: used ranked candidates')
        info['hit_output_limit'] = sum(r['trace']['hit_output_limit'] for r in recs)
        info['empty_answer'] = sum(r['trace']['empty_answer'] for r in recs)

        # independent re-score with the frozen evaluator
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable, 'code/c_evaluate.py', '--split', split, '--gold', str(d / f'gold_subset_{split}.json'),
                   '--predictions', str(d / f'predictions_{cond}_{split}.jsonl'), '--condition', cond, '--out-dir', tmp]
            if split == 'test':
                cmd.append('--final-test')
            res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True,
                                 env={**os.environ, 'PYTHONPATH': str(ROOT / 'code')})
            if not check(res.returncode == 0, f'{cond}: re-score failed: {res.stderr.strip()[-300:]}'):
                return
            check(file_hash(Path(tmp) / f'scores_{cond}_{split}.jsonl') == file_hash(d / f'scores_{cond}_{split}.jsonl'),
                  f'{cond}: saved scores differ from a fresh official re-score')
        rows = {r['question_id']: r for r in rj(d / f'scores_{cond}_{split}.jsonl')}
        scores[cond] = rows
        info['answer_f1'] = 100 * sum(r['answer_f1'] for r in rows.values()) / len(rows)
        if cond in SELECTOR_CONDITIONS:
            info['evidence_f1'] = 100 * sum(r['evidence_f1'] for r in rows.values()) / len(rows)

    for cond in proto['conditions']:
        try:
            verify_condition(cond)
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as exc:
            check(False, f'{cond}: {type(exc).__name__}: {exc}')

    check(len(set(tokenizers.values())) <= 1, 'tokenizer identity differs across conditions')
    check(len(set(gold_subsets.values())) <= 1, 'gold subset differs across conditions')

    # pre-registered contrasts
    report['contrasts'] = {}
    bs = proto['bootstrap']
    for a, b in [tuple(c) for c in [proto['primary_contrast']] + proto['secondary_contrasts']]:
        if a in scores and b in scores:
            report['contrasts'][f'{a} - {b}'] = bootstrap(scores[a], scores[b], bs['resamples'], bs['seed'])
    pa, pb = proto['primary_contrast']
    if pa in scores and pb in scores:
        with tempfile.TemporaryDirectory() as tmp:
            os.symlink((args.root / 'human').resolve(), Path(tmp) / 'human')
            os.symlink((args.root / 'utility').resolve(), Path(tmp) / 'utility')
            try:
                ref = compare_utility_dev.compare(Path(tmp), resamples=bs['resamples'], seed=bs['seed'], split=split)
                mine = report['contrasts'][f'{pa} - {pb}']
                check(abs(ref['bootstrap']['difference_f1_points'] - mine['difference_f1_points']) < 1e-9 and
                      all(abs(x - y) < 1e-9 for x, y in zip(ref['bootstrap']['ci95_f1_points'], mine['ci95_f1_points'])),
                      'primary contrast disagrees with compare_utility_dev.py')
                report['compare_utility_dev'] = ref
            except ValueError as exc:
                check(False, f'compare_utility_dev.py refused the runs: {exc}')
        lo, hi = report['contrasts'][f'{pa} - {pb}']['ci95_f1_points']
        branch = 'includes_zero' if lo <= 0 <= hi else ('above_zero' if lo > 0 else 'below_zero')
        report['primary_decision'] = {'branch': branch, 'pre_registered_reading': proto['decision_rules'][branch]}

    report['failures'] = fails
    report['passed'] = not fails
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + '\n')
    summary = {c: round(v.get('answer_f1', float('nan')), 2) for c, v in report['conditions'].items()}
    print(json.dumps({'split': split, 'answer_f1': summary, 'passed': report['passed'], 'failures': fails,
                      'primary': report.get('primary_decision', {}).get('branch')}, indent=1, ensure_ascii=False))
    sys.exit(0 if not fails else 1)


if __name__ == '__main__':
    main()
