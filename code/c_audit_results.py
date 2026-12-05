import sys,json,hashlib,tarfile,tempfile,subprocess,csv,collections,re
from pathlib import Path
import numpy as np
import argparse
parser=argparse.ArgumentParser(description='Audit QASPER train/dev provenance, complete baseline records, input construction and official scores. No model inference or test access.')
parser.add_argument('--project-root',type=Path,default=Path('.'))
parser.add_argument('--runs-root',type=Path,required=True)
parser.add_argument('--official-release',type=Path,required=True)
parser.add_argument('--original-evaluator',type=Path,required=True)
parser.add_argument('--out-dir',type=Path,required=True)
args=parser.parse_args()
ROOT=args.project_root.resolve()
CODE=ROOT/'code';sys.path.insert(0,str(CODE))
from common import read_jsonl
from data_prep import process_split
from c_runtime import file_hash,digest,recover_journal
from c_preflight import load_dataset,load_selections
from c_prompt import build_input,normalize_answer
from c_generate import tokenizer_identity
from c_review_outputs import spreadsheet_text
from c_evaluate import evaluate_predictions
from transformers import AutoTokenizer
OUT=args.out_dir;OUT.mkdir(parents=True,exist_ok=True)
RUNS=args.runs_root
checks=[]
def check(name,ok,detail=None):
 checks.append({'check':name,'passed':bool(ok),'detail':detail})
 if not ok: raise AssertionError((name,detail))
archive=args.official_release
check('official_release_sha256',file_hash(archive)=='a28fdf966db827bcee3d873107d6b6669864fb7ca8fbf73a192f5e39191bdb5a',file_hash(archive))
raw={};stats={}
with tarfile.open(archive) as t, tempfile.TemporaryDirectory() as tmp:
 for split in ['train','dev']:
  name=f'qasper-{split}-v0.3.json'; member=next(m for m in t.getmembers() if Path(m.name).name==name)
  data=t.extractfile(member).read();local=ROOT/'data/raw'/name
  check(f'{split}_raw_official_bytes',data==local.read_bytes(),{'sha256':file_hash(local)})
  raw[split]=json.loads(data)
  stats[split]=process_split(raw[split],split,Path(tmp))
  for kind in ['questions','candidates']:
   name=f'{kind}_{split}.jsonl'
   check(f'{split}_{kind}_regeneration',(Path(tmp)/name).read_bytes()==(ROOT/'data/processed'/name).read_bytes())
questions={s:read_jsonl(ROOT/f'data/processed/questions_{s}.jsonl') for s in ['train','dev']}
check('train_dev_paper_ids_disjoint',not(set(raw['train'])&set(raw['dev'])))
check('train_dev_question_ids_disjoint',not({q['question_id'] for q in questions['train']}&{q['question_id'] for q in questions['dev']}))
check('unique_question_ids',all(len(q)==len({x['question_id'] for x in q}) for q in questions.values()))
papers,dev=load_dataset(ROOT/'data/processed');qm={q['question_id']:q for q in dev}
selections={m:load_selections(ROOT/f'outputs/selectors/{m}/selections_{m}_dev.jsonl',papers,dev,m) for m in ['human','bm25']}
for m in selections:check(f'{m}_selection_coverage',len(selections[m])==1005)
refstats={'questions':len(dev),'papers':len(papers),'annotations':sum(len(q['references']) for q in dev),
 'float_questions':sum(q['has_float_evidence'] for q in dev),
 'float_annotations':sum(any(e.startswith('FLOAT SELECTED: ') for e in r['evidence']) for q in dev for r in q['references']),
 'mixed_answerability_questions':sum(any(r['type']=='none' for r in q['references']) and any(r['type']!='none' for r in q['references']) for q in dev),
 'conflicting_boolean_questions':sum({'Yes','No'} <= {r['answer'] for r in q['references'] if r['type']=='boolean'} for q in dev),
 'reference_type_disagreement_questions':sum(len({r['type'] for r in q['references']})>1 for q in dev),
 'first_reference_type_counts':dict(collections.Counter(q['references'][0]['type'] for q in dev))}
eval_orig=args.original_evaluator
check('evaluator_matches_original_download',file_hash(CODE/'third_party/qasper_evaluator.py')==file_hash(eval_orig))
tok=AutoTokenizer.from_pretrained('Qwen/Qwen2.5-7B-Instruct',revision='a09a35458c702b33eeacc393d103063234e8bc28',local_files_only=True,trust_remote_code=False)
summary={};scoremaps={};recordsby={};review=[];sig=None
for cond in ['question-only','full16k','human','bm25']:
 d=RUNS/cond;run=json.loads((d/'run.json').read_text());current=run['comparison_signature']
 check(cond+'_complete_full_dev',run['status']=='complete' and run['num_questions']==1005 and not run['is_subset'])
 check(cond+'_comparison_signature',sig is None or sig==current);sig=current
 check(cond+'_local_tokenizer_fingerprint',tokenizer_identity(tok)==current['tokenizer'])
 check(cond+'_gold_subset_is_official_dev',json.loads((d/'gold_subset_dev.json').read_text())==raw['dev'])
 for name,h in current['data_sha256'].items():
  path=ROOT/('data/raw' if name.startswith('qasper-') else 'data/processed')/name
  check(cond+'_data_hash_'+name,file_hash(path)==h)
 for name,h in current['code_sha256'].items():check(cond+'_code_hash_'+name,file_hash(CODE/name)==h)
 for name,key in [('inputs_dev.jsonl','inputs_file_sha256'),('gold_subset_dev.json','gold_subset_file_sha256')]:check(cond+'_'+name+'_hash',file_hash(d/name)==run[key])
 if cond in selections:check(cond+'_selection_hash',file_hash(ROOT/f'outputs/selectors/{cond}/selections_{cond}_dev.jsonl')==run['resume_contract']['selection_sha256'])
 prepared=read_jsonl(d/'inputs_dev.jsonl');records,repair=recover_journal(d/'records_dev.jsonl',prepared)
 check(cond+'_journal_complete',len(records)==1005 and repair==0 and {r['question_id'] for r in records}==set(qm))
 check(cond+'_prediction_export',read_jsonl(d/f'predictions_{cond}_dev.jsonl')==[r['prediction'] for r in records])
 check(cond+'_trace_export',read_jsonl(d/'generation_dev.jsonl')==[r['trace'] for r in records])
 for item,record in zip(prepared,records):
  q=qm[item['question_id']];expected=build_input(q,papers[q['paper_id']],cond,tok,selections.get(cond,{}).get(q['question_id']))
  expected['has_float_evidence']=q['has_float_evidence'];expected['prompt_tokens']=len(tok.apply_chat_template(expected['messages'],tokenize=True,add_generation_prompt=True,return_dict=False))
  if item!=expected:raise AssertionError(('input_rebuild',cond,item['question_id']))
  if record['prediction']['predicted_answer']!=normalize_answer(record['trace']['raw_answer']):raise AssertionError('answer mismatch')
 check(cond+'_all_inputs_rebuilt',True)
 result,scores=evaluate_predictions(raw['dev'],[r['prediction'] for r in records],cond)
 cli=subprocess.run([sys.executable,str(eval_orig),'--gold',str(ROOT/'data/raw/qasper-dev-v0.3.json'),'--predictions',str(d/f'predictions_{cond}_dev.jsonl')],capture_output=True,text=True,check=True)
 check(cond+'_independent_official_cli',json.loads(cli.stdout)==result)
 check(cond+'_saved_metrics',result==json.loads((d/f'metrics_{cond}_dev.json').read_text()))
 sm={s['question_id']:s for s in scores};scoremaps[cond]=sm;recordsby[cond]={r['question_id']:r for r in records}
 mean=lambda ids:100*sum(sm[i]['answer_f1'] for i in ids)/len(ids) if ids else None
 flagged=[r for r in records if r['trace']['hit_output_limit']]
 stable={kind:[q['question_id'] for q in dev if q['references'][0]['type']==kind] for kind in ['extractive','abstractive','boolean','none']}
 summary[cond]={'answer_f1':100*result['Answer F1'],'evidence_f1':100*result['Evidence F1'] if cond in selections else None,
 'missing':result['Missing predictions'],'empty':sum(not r['prediction']['predicted_answer'] for r in records),'output_limit':len(flagged),
 'input_truncated':sum(i['evidence_truncated'] for i in prepared),'input_max_tokens':max(i['prompt_tokens'] for i in prepared),
 'unanswerable_predictions':sum(r['prediction']['predicted_answer']=='Unanswerable' for r in records),
 'generation_seconds':run['successful_inference_seconds'],'model_load_seconds':run['model_load_seconds'],'peak_allocated_gib':run['peak_allocated_bytes']/2**30,
 'float_answer_f1':mean([q['question_id'] for q in dev if q['has_float_evidence']]),
 'nonfloat_answer_f1':mean([q['question_id'] for q in dev if not q['has_float_evidence']]),
 'fixed_first_reference_type_f1':{k:mean(v) for k,v in stable.items()},
 'official_best_reference_type_counts':dict(collections.Counter(s['answer_type'] for s in scores)),
 'output_limit_f1':mean([r['question_id'] for r in flagged]),'nonlimit_f1':mean([r['question_id'] for r in records if not r['trace']['hit_output_limit']]),
 'flagged_only_score_bounds':[100*sum(sm[r['question_id']]['answer_f1'] for r in records if not r['trace']['hit_output_limit'])/1005,100*(sum(sm[r['question_id']]['answer_f1'] for r in records if not r['trace']['hit_output_limit'])+len(flagged))/1005]}
 for r in flagged:
  q=qm[r['question_id']];review.append({'condition':cond,'question_id':q['question_id'],'question':q['question'],'reference_answers':json.dumps([x['answer'] for x in q['references']],ensure_ascii=False),'raw_answer':r['trace']['raw_answer'],'answer_f1':sm[q['question_id']]['answer_f1'],'has_float_evidence':q['has_float_evidence'],'output_tokens':r['trace']['output_tokens']})
 print(cond,summary[cond],flush=True)
# Paired paper-cluster bootstrap; preserves dependence among questions from one paper.
pids=sorted(papers);rng=np.random.default_rng(20261116);counts=np.array([sum(q['paper_id']==pid for q in dev) for pid in pids])
boot=rng.integers(0,len(pids),(4000,len(pids)));comparisons={}
for a,b in [('human','bm25'),('full16k','human'),('full16k','bm25')]:
 delta=np.array([sum(scoremaps[a][q['question_id']]['answer_f1']-scoremaps[b][q['question_id']]['answer_f1'] for q in dev if q['paper_id']==pid) for pid in pids])
 draws=100*delta[boot].sum(1)/counts[boot].sum(1)
 diffs=[scoremaps[a][q['question_id']]['answer_f1']-scoremaps[b][q['question_id']]['answer_f1'] for q in dev]
 comparisons[a+'_minus_'+b]={'difference_f1_points':100*sum(diffs)/1005,'paper_cluster_bootstrap_95_percentile_ci':np.quantile(draws,[.025,.975]).tolist(),'wins':sum(x>0 for x in diffs),'ties':sum(x==0 for x in diffs),'losses':sum(x<0 for x in diffs),'resamples':4000,'seed':20261116}
with (OUT/'output_limit_review.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(review[0]));w.writeheader();w.writerows({k:spreadsheet_text(v) for k,v in row.items()} for row in review)
(OUT/'audit.json').write_text(json.dumps({'checks':checks,'data_stats':stats,'reference_stats':refstats,'conditions':summary,'comparisons':comparisons,'scope':'train/dev only; no test read; no new inference; model weights not independently hashed locally; selector training provenance requires A/B confirmation'},ensure_ascii=False,indent=2))
# All 1005-question paired differences, for reproducible case selection.
with (OUT/'paired_question_scores.jsonl').open('w') as f:
 for q in dev:
  i=q['question_id'];f.write(json.dumps({'question_id':i,'paper_id':q['paper_id'],'question':q['question'],'has_float_evidence':q['has_float_evidence'],'scores':{c:scoremaps[c][i]['answer_f1'] for c in summary},'answers':{c:recordsby[c][i]['prediction']['predicted_answer'] for c in summary}},ensure_ascii=False)+'\n')
print('PASS',len(checks),'checks',len(review),'output-limit cases')
