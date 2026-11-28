"""Compare complete frozen human/utility runs (dev, or the single test run) with paired paper bootstrap."""
import argparse
import collections
import json
import math
import random
from pathlib import Path


EXPECTED_QUESTIONS = {'dev': 1005, 'test': 1451}


def compare(root, resamples=4000, seed=20261116, split='dev'):
    n_q = EXPECTED_QUESTIONS[split]
    manifests = {name: json.loads((root/name/'run.json').read_text()) for name in ('human','utility')}
    for name, run in manifests.items():
        if run.get('split', 'dev') != split:
            raise ValueError(f'{name} is a {run.get("split")} run, not {split}')
        if run['status'] != 'complete' or run['completed_questions'] != n_q:
            raise ValueError(f'{name} is not a complete {n_q}-question run')
    hc, uc = [manifests[n]['resume_contract']['comparison'] for n in ('human','utility')]
    for key in ('model','revision','dtype','tokenizer','prompt_sha256','generation','data_sha256','code_sha256','adapter_sha256'):
        if key not in hc or key not in uc or hc[key] != uc[key]:
            raise ValueError(f'Frozen comparison identity mismatch: {key}')
    def read(name):
        rows=[json.loads(line) for line in (root/name/f'scores_{name}_{split}.jsonl').read_text().splitlines()]
        mapped={r['question_id']:r for r in rows}
        if len(rows)!=n_q or len(mapped)!=n_q:
            raise ValueError(f'{name}: missing/duplicate scores')
        for r in rows:
            if r['missing'] or any(not math.isfinite(r[k]) or not 0<=r[k]<=1 for k in ('answer_f1','evidence_f1')):
                raise ValueError(f'{name}: invalid score row')
        return mapped
    human, utility = read('human'), read('utility')
    if human.keys() != utility.keys():
        raise ValueError('Question coverage differs')
    groups=collections.defaultdict(list)
    for qid,h in human.items():
        u=utility[qid]
        if h['paper_id']!=u['paper_id']:
            raise ValueError('Paper IDs differ')
        groups[h['paper_id']].append((h,u))
    # Each draw resamples papers, retaining every question belonging to that paper.
    rng=random.Random(seed)
    sums=[(len(rows),sum(u['answer_f1']-h['answer_f1'] for h,u in rows)) for rows in groups.values()]
    draws=[]
    for _ in range(resamples):
        selected=rng.choices(sums,k=len(sums))
        draws.append(100*sum(total for _,total in selected)/sum(n for n,_ in selected))
    draws.sort()
    def quantile(p):
        pos=(len(draws)-1)*p; lo=int(pos); hi=min(lo+1,len(draws)-1)
        return draws[lo]+(draws[hi]-draws[lo])*(pos-lo)
    result={'split':split,'questions':n_q,'papers':len(groups),'k':3,
        'answer_f1_percent':{n:100*sum(r['answer_f1'] for r in rows.values())/n_q for n,rows in [('human',human),('utility',utility)]},
        'evidence_f1_percent':{n:100*sum(r['evidence_f1'] for r in rows.values())/n_q for n,rows in [('human',human),('utility',utility)]},
        'bootstrap':{'contrast':'utility_minus_human','resamples':resamples,'seed':seed,
                     'rng':'Python random.Random, paired paper-cluster percentile bootstrap',
                     'ci95_f1_points':[quantile(.025),quantile(.975)]}}
    result['bootstrap']['difference_f1_points']=result['answer_f1_percent']['utility']-result['answer_f1_percent']['human']
    result['generation_checks']={}
    for name in ('human','utility'):
        traces=[json.loads(x) for x in (root/name/f'generation_{split}.jsonl').read_text().splitlines()]
        if len(traces)!=n_q or {r['question_id'] for r in traces}!=set(human):
            raise ValueError('Generation telemetry coverage differs')
        result['generation_checks'][name]={key:sum(bool(r[key]) for r in traces) for key in ('hit_output_limit','empty_answer')}
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--split',choices=('dev','test'),default='dev')
    args=parser.parse_args()
    result=compare(args.root,split=args.split)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
