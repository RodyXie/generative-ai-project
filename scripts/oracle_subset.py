"""Fixed oracle subset for QASPER dev, and same-subset comparison of frozen runs.

Subset rule (fixed before any oracle prediction exists):
  - the question has at least one eligible reference (answerable, nonempty
    evidence, every evidence string mapped to a candidate), and
  - EVERY reference of the question is extractive or abstractive.
The second clause drops questions where any annotator answered yes/no or
unanswerable, so supplying oracle evidence cannot leak the answer type.
Oracle evidence is the existing `oracle` condition in code/c_prompt.py: the
evidence_ids of the first eligible reference, shown in document order.

  python scripts/oracle_subset.py make     # writes configs/c_oracle_subset_dev.json
  python scripts/oracle_subset.py compare  # needs outputs/c/qlora-dev/oracle (subset run)
"""
import argparse
import hashlib
import json
import random
from pathlib import Path

TYPES = ('extractive', 'abstractive')
QUESTIONS = Path('data/processed/questions_dev.jsonl')
SUBSET = Path('configs/c_oracle_subset_dev.json')
ROOT = Path('outputs/c/qlora-dev')
SEED, RESAMPLES = 20261116, 4000


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def make():
    qs = [json.loads(line) for line in QUESTIONS.read_text().splitlines()]
    keep = []
    for q in qs:
        refs = q['references']
        first = next((r for r in refs if r['eligible']), None)
        if first and first['type'] in TYPES and all(r['type'] in TYPES for r in refs):
            keep.append(q)
    doc = {'schema_version': 1, 'split': 'dev',
           'purpose': 'oracle-evidence upper reference; all methods are rescored on this same subset',
           'rule': 'has an eligible reference AND every reference type is extractive or abstractive',
           'oracle_evidence': 'evidence_ids of the first eligible reference (c_prompt.py oracle condition)',
           'source_questions_sha256': sha(QUESTIONS),
           'questions': len(keep), 'papers': len({q['paper_id'] for q in keep}),
           'first_eligible_type_counts': {t: sum(next(r for r in q['references'] if r['eligible'])['type'] == t
                                                 for q in keep) for t in TYPES},
           'questions_with_float_evidence': sum(q['has_float_evidence'] for q in keep),
           'question_ids': [q['question_id'] for q in keep]}
    SUBSET.write_text(json.dumps(doc, indent=1) + '\n')
    print(f"{doc['questions']} questions, {doc['papers']} papers -> {SUBSET}")


def scores(cond, ids):
    path = ROOT / cond / f'scores_{cond}_dev.jsonl'
    rows = {r['question_id']: r for r in map(json.loads, path.read_text().splitlines())}
    if not ids <= rows.keys():
        raise ValueError(f'{cond}: subset questions missing')
    if any(rows[q]['missing'] for q in ids):
        raise ValueError(f'{cond}: missing prediction inside subset')
    return {q: rows[q] for q in ids}


def bootstrap(a, b, ids):
    """Paired paper-cluster percentile bootstrap of mean(b - a) in F1 points."""
    papers = {}
    for q in ids:
        papers.setdefault(a[q]['paper_id'], []).append(b[q]['answer_f1'] - a[q]['answer_f1'])
    sums = [(len(v), sum(v)) for v in papers.values()]
    rng, draws = random.Random(SEED), []
    for _ in range(RESAMPLES):
        pick = rng.choices(sums, k=len(sums))
        draws.append(100 * sum(s for _, s in pick) / sum(n for n, _ in pick))
    draws.sort()

    def quant(p):
        pos = (len(draws) - 1) * p
        lo = int(pos); hi = min(lo + 1, len(draws) - 1)
        return draws[lo] + (draws[hi] - draws[lo]) * (pos - lo)
    diff = 100 * sum(b[q]['answer_f1'] - a[q]['answer_f1'] for q in ids) / len(ids)
    return {'difference_f1_points': diff, 'ci95_f1_points': [quant(.025), quant(.975)], 'papers': len(papers)}


def compare():
    sub = json.loads(SUBSET.read_text())
    if sub['source_questions_sha256'] != sha(QUESTIONS):
        raise ValueError('Subset belongs to a different processed dev file')
    ids = set(sub['question_ids'])
    oracle_run = json.loads((ROOT / 'oracle' / 'run.json').read_text())
    if oracle_run['status'] != 'complete' or oracle_run['completed_questions'] != len(ids):
        raise ValueError('Oracle run is not complete on the subset')
    if set(oracle_run['resume_contract']['ordered_question_ids']) != ids:
        raise ValueError('Oracle run question set differs from the fixed subset')
    ref = json.loads((ROOT / 'human' / 'run.json').read_text())['resume_contract']['comparison']
    oc = oracle_run['resume_contract']['comparison']
    for key in ('model', 'revision', 'dtype', 'tokenizer', 'prompt_sha256', 'generation',
                'data_sha256', 'code_sha256', 'adapter_sha256'):
        if oc.get(key) != ref.get(key):
            raise ValueError(f'Oracle frozen identity differs from human run: {key}')
    conds = ['question-only', 'full16k', 'full4k', 'bm25', 'human', 'utility', 'oracle']
    s = {c: scores(c, ids) for c in conds}
    mean = lambda c, k: 100 * sum(s[c][q][k] for q in ids) / len(ids)
    out = {'split': 'dev', 'generator': 'frozen QLoRA adapter (bfloat16 base), k=3 for selectors',
           'subset_file': str(SUBSET), 'subset_sha256': sha(SUBSET),
           'questions': len(ids), 'papers': sub['papers'],
           'answer_f1_percent': {c: mean(c, 'answer_f1') for c in conds},
           'evidence_f1_percent': {c: mean(c, 'evidence_f1') for c in ('bm25', 'human', 'utility', 'oracle')},
           'bootstrap': {'resamples': RESAMPLES, 'seed': SEED,
                         'rng': 'Python random.Random, paired paper-cluster percentile bootstrap',
                         'oracle_minus_human': bootstrap(s['human'], s['oracle'], ids),
                         'oracle_minus_utility': bootstrap(s['utility'], s['oracle'], ids),
                         'human_minus_utility': bootstrap(s['utility'], s['human'], ids)},
           'note': 'Oracle Evidence-F1 is high by construction; utility oracle is not implemented and not reported.'}
    gen = [json.loads(x) for x in (ROOT / 'oracle' / 'generation_dev.jsonl').read_text().splitlines()]
    out['oracle_generation_checks'] = {k: sum(bool(r[k]) for r in gen) for k in ('hit_output_limit', 'empty_answer')}
    (ROOT / 'oracle_subset_compare.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps({k: out[k] for k in ('questions', 'answer_f1_percent', 'bootstrap')}, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('action', choices=['make', 'compare'])
    {'make': make, 'compare': compare}[p.parse_args().action]()
