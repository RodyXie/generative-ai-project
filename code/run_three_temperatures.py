from pathlib import Path
import os,subprocess,sys,zipfile,json,hashlib
project=Path(__file__).resolve().parent
os.chdir(project)
os.environ['PYTHONPATH']=str(project/'code')
os.environ['HF_HOME']='/workspace/hf-cache'
subprocess.run([sys.executable,'-m','pip','install','-r','requirements.txt'],check=True)
import torch
assert torch.cuda.is_available(), 'CUDA GPU required'
results=project/'results';results.mkdir(exist_ok=True)
def run(args):
 print('Starting:', ' '.join(map(str,args)),flush=True)
 subprocess.run([sys.executable,'-u',*map(str,args)],check=True)
for label in ('tau0p1','tau0p3'):
 folder=results/label
 selection=folder/'utility/selections_utility_dev.jsonl'
 if selection.exists():
  print('Reusing completed rankings; no retraining:',label,flush=True)
  config=json.loads((folder/'utility/config.json').read_text())
  assert Path(config['targets']).name == f'targets_{label}.jsonl', 'Saved model target mismatch'
 else:
  if folder.exists():raise RuntimeError(f'{folder} is incomplete; inspect before restarting')
  folder.mkdir()
  run(['code/train_selector.py','--targets',project/f'targets/targets_{label}.jsonl','--name','utility','--out_dir',folder])
 run(['code/validate_utility.py','selections',selection])
 with (folder/'eval_dev_k3.json').open('w') as f:
  subprocess.run([sys.executable,'code/eval_selection.py','--selections',str(selection),'--k','3'],stdout=f,check=True)
# tau=1.0 is the already completed BF16 run, not a new retraining.
with zipfile.ZipFile(project/'tau1p0_existing.zip') as z:z.extractall(results/'tau1p0')
run(['code/validate_utility.py','selections',results/'tau1p0/selectors/utility/selections_utility_dev.jsonl'])
summary={}
for label in ('tau0p1','tau0p3','tau1p0'):
 p=results/label/('eval_utility_dev_k3.json' if label=='tau1p0' else 'eval_dev_k3.json')
 summary[label]=json.loads(p.read_text())
(results/'comparison.json').write_text(json.dumps(summary,indent=2))
print('Evidence metrics:',json.dumps(summary,indent=2),flush=True)
(results/'README.txt').write_text('Three utility temperatures. tau0p1 and tau0p3 newly trained; tau1p0 reused from completed A100 BF16 run. All use identical shared selector defaults and the same frozen BF16 raw scores. Read comparison.json as sensitivity results, not held-out selection evidence. Answer F1 still requires C to generate/evaluate each version. Training-only KL recommends 0.3; this is not evidence that 0.3 maximizes QA scores.\n')
checks={str(p.relative_to(results)):hashlib.sha256(p.read_bytes()).hexdigest() for p in results.rglob('*') if p.is_file()}
(results/'checksums.json').write_text(json.dumps(checks,indent=2))
archive=Path('/workspace/utility_three_temperature_results.zip')
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
 for p in results.rglob('*'):
  if p.is_file():z.write(p,p.relative_to(results))
print('ALL DONE: three-temperature results:',archive,flush=True)
