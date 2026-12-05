"""Select temperature using macro KL(human || utility) on TRAIN only.

This is retrospective alignment analysis, not validation of downstream QA quality.
No dev/test inputs or metrics are read. All eligible human annotations contribute
through the existing human training target distribution.
"""
import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def metrics(utility, human, temperature):
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError('temperature must be finite and positive')
    maximum = max(utility.values())
    scaled = {k: (v-maximum)/temperature for k,v in utility.items()}
    log_z = math.log(math.fsum(math.exp(v) for v in scaled.values()))
    logp = {k: v-log_z for k,v in scaled.items()}
    probabilities = {k: math.exp(v) for k,v in logp.items()}
    return {
        'kl_human_to_utility_nats': math.fsum(v*(math.log(v)-logp[k]) for k,v in human.items() if v>0),
        'human_evidence_probability': math.fsum(probabilities[k] for k,v in human.items() if v>0),
        'entropy_nats': -math.fsum(probabilities[k]*v for k,v in logp.items()),
        'top3_probability': math.fsum(sorted(probabilities.values(),reverse=True)[:3]),
    }


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw',type=Path,default=Path('outputs/selectors/utility/qlora_train_raw.jsonl'))
    p.add_argument('--human',type=Path,default=Path('data/processed/targets_human_train.jsonl'))
    p.add_argument('--out-dir',type=Path,default=Path('outputs/analysis/utility_temperature_train'))
    a=p.parse_args()
    rows=read(a.raw); humans=read(a.human)
    byid={r['question_id']:r for r in humans}
    assert len(byid)==len(humans)==len(rows)==2172
    assert {r['question_id'] for r in rows}==set(byid)
    detailed=[]
    for r in rows:
        h=byid[r['question_id']]
        assert h['paper_id']==r['paper_id']
        assert set(h['targets'])<=set(r['utility'])
        assert all(math.isfinite(v) for v in r['utility'].values())
        assert all(math.isfinite(v) and v>=0 for v in h['targets'].values())
        assert math.isclose(math.fsum(h['targets'].values()),1,abs_tol=1e-6)
        for t in (0.1,0.3,1.0):
            detailed.append({'question_id':r['question_id'],'paper_id':r['paper_id'],'temperature':t,
                             **metrics(r['utility'],h['targets'],t)})
    aggregates=[]
    for t in (0.1,0.3,1.0):
        selected=[r for r in detailed if r['temperature']==t]
        aggregates.append({'temperature':t,'questions':len(selected),
            **{f'mean_{k}':statistics.mean(r[k] for r in selected) for k in metrics(rows[0]['utility'],byid[rows[0]['question_id']]['targets'],t)}})
    winner=min(aggregates,key=lambda r:(r['mean_kl_human_to_utility_nats'],r['temperature']))['temperature']
    result={'split':'train','selection_rule':'Minimum macro-averaged KL(human targets || utility softmax) over fixed candidates {0.1,0.3,1.0}; tie-break lower temperature.',
      'analysis_timing':'Retrospective: conducted after initial tau=1.0 run and its dev evidence results existed. Rule agreed before computing this comparison; no dev metrics are read or used by this script.',
      'human_definition':'Existing human targets: average uniform evidence distributions across ALL eligible annotations, unlike utility scoring reference which uses first eligible annotation.',
      'limitation':'Optimizes agreement with human evidence on training questions, not held-out Answer F1. Does not establish best downstream temperature. Temperature changes probabilities, not utility rankings.',
      'raw_sha256':hashlib.sha256(a.raw.read_bytes()).hexdigest(),
      'human_targets_sha256':hashlib.sha256(a.human.read_bytes()).hexdigest(),
      'results':aggregates,'selected_temperature':winner}
    a.out_dir.mkdir(parents=True,exist_ok=True)
    (a.out_dir/'comparison.json').write_text(json.dumps(result,indent=2)+'\n')
    with (a.out_dir/'per_question.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(detailed[0]),lineterminator="\n");writer.writeheader();writer.writerows(detailed)
    with (a.out_dir/'comparison.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(aggregates[0]),lineterminator="\n");writer.writeheader();writer.writerows(aggregates)
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
