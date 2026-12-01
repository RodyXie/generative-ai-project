"""Dev-only checks of three limitations (no test data, no new generation).

  L3  evidence length:   utility uses ~8-10% more evidence tokens than human. Does the
                         utility-human Answer F1 difference hold where utility's evidence is
                         NOT longer than human's? Is the per-question F1 difference related
                         to the token difference?
  L6  128-token cap:     recompute the main contrasts after dropping every question on which
                         any compared condition hit the output cap.
  L1  complementarity:   utility scores passages one at a time. If that misses complementary
                         evidence, utility should fall behind on questions whose (first eligible)
                         gold evidence spans 2+ passages. Also: how much do the three selected
                         passages repeat each other (token Jaccard), human vs utility?

Run from $C (src/generative-ai-project):  python3 -I <this> <out.json>
Bootstrap: paired paper-cluster percentile bootstrap, same algorithm and seed as
scripts/compare_utility_dev.py (4,000 resamples, seed 20261116).
"""
import collections
import json
import random
import re
import sys
from pathlib import Path

OUT = Path(sys.argv[1])
RUNS = {
    'full4k': 'outputs/c/qlora-dev/full4k', 'full16k': 'outputs/c/qlora-dev/full16k',
    'bm25': 'outputs/c/qlora-dev/bm25', 'human': 'outputs/c/qlora-dev/human',
    'utility_tau1.0': 'outputs/c/qlora-dev/utility', 'utility_tau0.3': 'outputs/c/utility-temperatures/tau0p3',
    'utility_tau0.1': 'outputs/c/utility-temperatures/tau0p1',
}
UTIL = ('utility_tau0.1', 'utility_tau0.3', 'utility_tau1.0')


def rj(p):
    return [json.loads(l) for l in open(p) if l.strip()]


def cond_name(d):
    return json.load(open(Path(d) / 'run.json'))['condition']


S, R = {}, {}
for name, d in RUNS.items():
    c = cond_name(d)
    S[name] = {r['question_id']: r for r in rj(Path(d) / f'scores_{c}_dev.jsonl')}
    R[name] = {r['question_id']: r['trace'] for r in rj(Path(d) / 'records_dev.jsonl')}
QIDS = sorted(S['human'])
assert all(set(S[n]) == set(QIDS) == set(R[n]) for n in RUNS)
PAPER = {q: S['human'][q]['paper_id'] for q in QIDS}


def boot(qids, a, b, n=4000, seed=20261116):
    groups = collections.defaultdict(list)
    for q in qids:
        groups[PAPER[q]].append(S[a][q]['answer_f1'] - S[b][q]['answer_f1'])
    sums = [(len(v), sum(v)) for v in groups.values()]
    rng = random.Random(seed)
    draws = sorted(100 * sum(t for _, t in sel) / sum(k for k, _ in sel)
                   for sel in (rng.choices(sums, k=len(sums)) for _ in range(n)))

    def q(p):
        pos = (len(draws) - 1) * p
        lo = int(pos)
        hi = min(lo + 1, len(draws) - 1)
        return draws[lo] + (draws[hi] - draws[lo]) * (pos - lo)
    diff = 100 * sum(S[a][x]['answer_f1'] - S[b][x]['answer_f1'] for x in qids) / len(qids)
    return {'n': len(qids), 'papers': len(groups), 'diff': round(diff, 2), 'ci95': [round(q(.025), 2), round(q(.975), 2)]}


def mean_f1(name, qids):
    return round(100 * sum(S[name][q]['answer_f1'] for q in qids) / len(qids), 2)


def spearman(x, y):
    def ranks(v):
        order = sorted(range(len(v)), key=lambda i: v[i])
        r = [0.0] * len(v)
        i = 0
        while i < len(v):
            j = i
            while j + 1 < len(v) and v[order[j + 1]] == v[order[i]]:
                j += 1
            for k in range(i, j + 1):
                r[order[k]] = (i + j) / 2
            i = j + 1
        return r
    rx, ry = ranks(x), ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx = sum((a - mx) ** 2 for a in rx) ** .5
    vy = sum((b - my) ** 2 for b in ry) ** .5
    return round(cov / (vx * vy), 3)


out = {'split': 'dev', 'questions': len(QIDS), 'bootstrap': '4000 resamples, seed 20261116, paired paper clusters'}

# ---------------- L3 evidence length ----------------
tok = {n: {q: R[n][q]['evidence_tokens'] for q in QIDS} for n in ('human', 'bm25') + UTIL}
L3 = {'mean_evidence_tokens': {n: round(sum(v.values()) / len(v)) for n, v in tok.items()}}
for u in UTIL:
    not_longer = [q for q in QIDS if tok[u][q] <= tok['human'][q]]
    longer = [q for q in QIDS if tok[u][q] > tok['human'][q]]
    same_set = [q for q in QIDS if set(R[u][q]['candidate_ids']) == set(R['human'][q]['candidate_ids'])]
    diff_sets = [q for q in QIDS if q not in set(same_set)]
    dtok = [tok[u][q] - tok['human'][q] for q in diff_sets]
    df1 = [S[u][q]['answer_f1'] - S['human'][q]['answer_f1'] for q in diff_sets]
    same = set(same_set)
    L3[u] = {
        'all': boot(QIDS, u, 'human'),
        'utility_not_longer_than_human': boot(not_longer, u, 'human'),
        'utility_longer_than_human': boot(longer, u, 'human'),
        'differing_top3_and_not_longer': boot([q for q in not_longer if q not in same], u, 'human'),
        'identical_top3': boot(same_set, u, 'human'),
        'identical_top3_questions': len(same_set),
        'spearman_token_diff_vs_f1_diff_on_differing_top3': spearman(dtok, df1),
        'differing_top3_questions': len(diff_sets),
    }

# ---------------- L6 output cap ----------------
compared = ['full4k', 'full16k', 'bm25', 'human'] + list(UTIL)
capped = {q for q in QIDS if any(R[n][q]['hit_output_limit'] for n in compared)}
keep = [q for q in QIDS if q not in capped]
L6 = {'conditions_considered': compared,
      'cap_hits_per_condition': {n: sum(R[n][q]['hit_output_limit'] for q in QIDS) for n in compared},
      'questions_dropped': len(capped), 'questions_kept': len(keep),
      'answer_f1_kept': {n: mean_f1(n, keep) for n in compared},
      'answer_f1_all': {n: mean_f1(n, QIDS) for n in compared},
      'contrasts_all': {}, 'contrasts_kept': {}}
for a, b in [('utility_tau0.1', 'human'), ('utility_tau0.3', 'human'), ('utility_tau1.0', 'human'),
             ('human', 'bm25'), ('full16k', 'full4k'), ('full16k', 'human')]:
    L6['contrasts_all'][f'{a} - {b}'] = boot(QIDS, a, b)
    L6['contrasts_kept'][f'{a} - {b}'] = boot(keep, a, b)

# ---------------- L1 complementarity ----------------
questions = {q['question_id']: q for q in rj('data/processed/questions_dev.jsonl')}
cands = {}
for paper in rj('data/processed/candidates_dev.jsonl'):
    for c in paper['candidates']:
        cands[c['id']] = c


def n_gold(q):
    ref = next((r for r in questions[q]['references'] if r['eligible']), None)
    return None if ref is None else len(ref['evidence_ids'])


def gold_set(q):
    ref = next((r for r in questions[q]['references'] if r['eligible']), None)
    return set(ref['evidence_ids']) if ref else set()


bucket = {}
for q in QIDS:
    k = n_gold(q)
    bucket[q] = 'no eligible evidence' if k is None else ('1 passage' if k == 1 else ('2 passages' if k == 2 else '3+ passages'))
L1 = {'groups': {}}
for g in ['1 passage', '2 passages', '3+ passages', 'no eligible evidence']:
    qs = [q for q in QIDS if bucket[q] == g]
    row = {'n': len(qs), 'answer_f1': {n: mean_f1(n, qs) for n in ('human',) + UTIL}}
    if g != 'no eligible evidence':
        # share of first-eligible gold passages recovered in the top-3 actually used
        row['gold_recall_at3'] = {n: round(100 * sum(len(gold_set(q) & set(R[n][q]['candidate_ids'])) / len(gold_set(q))
                                                     for q in qs) / len(qs), 2) for n in ('human',) + UTIL}
    row['contrasts'] = {f'{u} - human': boot(qs, u, 'human') for u in UTIL}
    L1['groups'][g] = row
multi = [q for q in QIDS if bucket[q] in ('2 passages', '3+ passages')]
L1['multi_passage_all'] = {f'{u} - human': boot(multi, u, 'human') for u in UTIL}


def words(t):
    return set(re.findall(r'[a-z0-9]+', t.lower()))


def redundancy(name):
    vals = []
    for q in QIDS:
        ids = R[name][q]['candidate_ids']
        ws = [words(cands[i]['text']) for i in ids]
        pairs = [(a, b) for i, a in enumerate(ws) for b in ws[i + 1:]]
        if pairs:
            vals.append(sum(len(a & b) / len(a | b) if a | b else 0 for a, b in pairs) / len(pairs))
    return round(sum(vals) / len(vals), 4)


def adjacency(name):
    n = 0
    for q in QIDS:
        paras = sorted(cands[i]['order'] for i in R[name][q]['candidate_ids'] if cands[i]['type'] == 'paragraph')
        n += any(b - a == 1 for a, b in zip(paras, paras[1:]))
    return round(100 * n / len(QIDS), 1)


L1['mean_pairwise_word_jaccard_within_top3'] = {n: redundancy(n) for n in ('human', 'bm25') + UTIL}
L1['pct_questions_with_adjacent_paragraphs_in_top3'] = {n: adjacency(n) for n in ('human', 'bm25') + UTIL}

out.update({'L3_evidence_length': L3, 'L6_output_cap': L6, 'L1_complementarity': L1})
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
print(json.dumps(out, indent=1, ensure_ascii=False))
