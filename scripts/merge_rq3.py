"""Merge the three RQ3 final label files and compute the team statistics (dev only).

Raw labels are kept unchanged. One rule is applied at merge time:
  * An item whose references are ALL Unanswerable (QASPER type "none") has no evidence to be
    sufficient for, so its sufficiency is recorded as N/A and it is left out of the sufficiency
    comparison. It is reported separately by whether each side abstained.
  * Items with MIXED references (some Unanswerable, some not) stay in the sufficiency analysis.
The rule reads every reference in questions_dev.jsonl, not the annotators' `reason` column.

Run from $C (src/generative-ai-project):
  python3 -I <this> <rq3_dir> <out_dir>
where <rq3_dir> holds rq3_{yudi,rody,lanfang}_final.csv and rq3_candidate_pool_k3.csv.
"""
import collections
import csv
import json
import sys
from pathlib import Path

RQ3, OUT = Path(sys.argv[1]), Path(sys.argv[2])
FILES = {'Yudi Guo': 'rq3_yudi_final.csv', 'Rody Xie': 'rq3_rody_final.csv', 'Lanfang Hai': 'rq3_lanfang_final.csv'}
COLS = ['item', 'question_id', 'annotator', 'overlap', 'sufficient', 'b_only_useful', 'a_only_useful', 'reason', 'notes']

Q = {json.loads(l)['question_id']: json.loads(l) for l in open('data/processed/questions_dev.jsonl') if l.strip()}
POOL = {r['question_id']: r for r in csv.DictReader(open(RQ3 / 'rq3_candidate_pool_k3.csv', encoding='utf-8-sig'))}

rows = []
for who, name in FILES.items():
    part = list(csv.DictReader(open(RQ3 / name, encoding='utf-8-sig')))
    assert all(r['annotator'] == who for r in part), f'{name}: annotator column'
    assert list(part[0])[:len(COLS)] == COLS, f'{name}: columns {list(part[0])}'
    rows += part
items = sorted(int(r['item']) for r in rows)
assert items == list(range(1, 75)), 'expected items 1..74, each labeled once'
assert len({r['question_id'] for r in rows}) == 74

abstain = lambda a: a.strip().lower() == 'unanswerable'
merged = []
for r in sorted(rows, key=lambda r: int(r['item'])):
    types = [x['type'] for x in Q[r['question_id']]['references']]
    p = POOL[r['question_id']]
    all_none = all(t == 'none' for t in types)
    m = {k: r[k] for k in COLS}
    m.update({
        'reference_types': '|'.join(types),
        'all_references_unanswerable': 'yes' if all_none else 'no',
        'mixed_unanswerable_reference': 'yes' if ('none' in types and not all_none) else 'no',
        'sufficient_for_analysis': 'N/A' if all_none else r['sufficient'],
        'abstained_human': ('yes' if abstain(p['answer_human']) else 'no') if all_none else '',
        'abstained_utility': ('yes' if abstain(p['answer_tau0.1']) else 'no') if all_none else '',
        'answer_f1_human': p['ansF1_human'], 'answer_f1_utility_tau0.1': p['ansF1_tau0.1'],
    })
    merged.append(m)

ana = [m for m in merged if m['all_references_unanswerable'] == 'no']
una = [m for m in merged if m['all_references_unanswerable'] == 'yes']
cnt = lambda key, rs: dict(collections.Counter(m[key] for m in rs).most_common())
suff = collections.Counter(m['sufficient_for_analysis'] for m in ana)
n = len(ana)
summary = {
    'split': 'dev', 'items': len(merged),
    'rule': 'all references Unanswerable -> sufficiency N/A, reported by abstention; mixed references stay in',
    'unanswerable_items': {
        'n': len(una), 'items': [int(m['item']) for m in una],
        'human_abstained': sum(m['abstained_human'] == 'yes' for m in una),
        'utility_abstained': sum(m['abstained_utility'] == 'yes' for m in una),
        'not_abstained_items': {'human': [int(m['item']) for m in una if m['abstained_human'] == 'no'],
                                'utility': [int(m['item']) for m in una if m['abstained_utility'] == 'no']},
    },
    'mixed_reference_items': [int(m['item']) for m in merged if m['mixed_unanswerable_reference'] == 'yes'],
    'sufficiency_items': n,
    'sufficient': dict(suff.most_common()),
    'human_sufficient': {'n': suff['A'] + suff['both'], 'pct': round(100 * (suff['A'] + suff['both']) / n, 1)},
    'utility_sufficient': {'n': suff['B'] + suff['both'], 'pct': round(100 * (suff['B'] + suff['both']) / n, 1)},
    'b_only_useful': cnt('b_only_useful', ana), 'a_only_useful': cnt('a_only_useful', ana),
    'reason': cnt('reason', ana),
    'reason_by_annotator': {w: cnt('reason', [m for m in ana if m['annotator'] == w]) for w in FILES},
    'sufficient_by_annotator': {w: cnt('sufficient_for_analysis', [m for m in ana if m['annotator'] == w]) for w in FILES},
}
OUT.mkdir(parents=True, exist_ok=True)
with open(OUT / 'rq3_merged.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(merged[0]))
    w.writeheader()
    w.writerows(merged)
(OUT / 'rq3_merged_summary.json').write_text(json.dumps(summary, indent=1, ensure_ascii=False) + '\n')
print(json.dumps(summary, indent=1, ensure_ascii=False))
