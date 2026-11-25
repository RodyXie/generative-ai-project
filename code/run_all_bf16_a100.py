"""Fresh full BF16 utility run on A100; never mixes FP16 labels."""
from pathlib import Path
import ast, hashlib, json, os, signal, subprocess, sys, time, zipfile
root=Path('/workspace')
project=root/'utility_a100_project'
run=root/'utility_run_bf16_a100'

# Stop only the old FP16-prefix workflow and descendants, not this BF16 job.
procs={}
for p in Path('/proc').iterdir():
    if not p.name.isdigit(): continue
    try:
        args=(p/'cmdline').read_bytes().decode().split('\0')
        status=(p/'status').read_text().splitlines()
        parent=int(next(l.split()[1] for l in status if l.startswith('PPid:')))
        procs[int(p.name)]=(parent,args)
    except (OSError,ValueError,StopIteration,UnicodeError): pass
old_paths={'/workspace/rerun_first376_a100.py','/workspace/utility_a100_project/code/score_utility_a100_first376.py'}
victims={pid for pid,(_,args) in procs.items() if any(a in old_paths for a in args)}
while True:
    extra={pid for pid,(parent,_) in procs.items() if parent in victims}
    if extra<=victims: break
    victims|=extra
for pid in victims:
    try: os.kill(pid,signal.SIGTERM)
    except ProcessLookupError: pass
if victims:
    print('Stopped old FP16 workflow PIDs:',sorted(victims),flush=True)
    time.sleep(3)
assert not run.exists(), 'BF16 output directory already exists. Inspect its log; do not overwrite or start twice.'
if not project.exists():
    with zipfile.ZipFile(root/'utility_a100_bundle.zip') as z:
        assert z.testzip() is None
        z.extractall(project)
os.chdir(project)
os.environ['PYTHONPATH']=str(project/'code')
os.environ['HF_HOME']='/workspace/hf-cache'
# Requirements already installed on the running Pod; pip retains matching packages.
subprocess.run([sys.executable,'-m','pip','install','-r','code/requirements_utility.txt'],check=True)
import torch
assert torch.cuda.is_available() and 'A100' in torch.cuda.get_device_name(), 'A100 required'
assert torch.cuda.is_bf16_supported(), 'Native BF16 required'
print('GPU:',torch.cuda.get_device_name(),'| REQUIRED PRECISION: torch.bfloat16 | fresh 2172 questions',flush=True)
source=project/'code/score_utility.py'
text=source.read_text()
marker='    model_path = args.model\n'
assert text.count(marker)==1
text=text.replace(marker, '''    assert device == "cuda" and dtype == torch.bfloat16, "STOP: actual scoring dtype is not BF16"
    print("CONFIRMED SCORING DTYPE:", dtype, "DEVICE:", torch.cuda.get_device_name(), flush=True)
'''+marker)
ast.parse(text)
scorer=project/'code/score_utility_bf16_checked.py'
scorer.write_text(text)
run.mkdir()
def execute(args):
    print('Starting:',' '.join(map(str,args)),flush=True)
    subprocess.run([sys.executable,'-u',*map(str,args)],check=True)
raw=run/'qlora_train_raw.jsonl'
# NO --gpu-fp16, NO --t4-offload, NO --resume, NO imported FP16 raw rows.
execute([scorer,'--prompt-module','c_prompt','--model','Qwen/Qwen2.5-7B-Instruct',
 '--revision','a09a35458c702b33eeacc393d103063234e8bc28',
 '--adapter','outputs/c/qlora-train-3/adapter','--sample','0',
 '--batch-size','4','--seed','13','--progress-every','1','--raw-output',raw])
manifest=json.loads(raw.with_suffix('.manifest.json').read_text())
assert manifest['dtype']=='torch.bfloat16' and manifest['questions']==2172
execute(['code/validate_utility.py','raw',raw])
targets=run/'targets_utility_train.jsonl'
execute(['code/score_utility.py','--raw-input',raw,'--temperature','1.0','--targets-output',targets])
execute(['code/train_selector.py','--targets',targets,'--name','utility','--out_dir',run/'selectors'])
selection=run/'selectors/utility/selections_utility_dev.jsonl'
execute(['code/validate_utility.py','selections',selection])
with (run/'eval_utility_dev_k3.json').open('w') as f:
    subprocess.run([sys.executable,'code/eval_selection.py','--selections',str(selection),'--k','3'],stdout=f,check=True)
(run/'score_utility_bf16_checked.py').write_text(text)
(run/'run_all_bf16_a100.py').write_bytes(Path(__file__).read_bytes())
(run/'PRECISION_NOTE.txt').write_text('All 2172 utility training questions freshly scored on A100 with torch.bfloat16, batch size 4, seed 13. No FP16 scores reused. Frozen C adapter, base revision, and prompt verified by scoring program. Temperature 1.0; unchanged selector defaults; all 1005 dev rankings validated. No test split used. This run supersedes earlier FP16 runs. Selector training uses the existing trainer default precision.\n')
(run/'temperature_decision.json').write_text(json.dumps({'temperature':1.0,'dev_tuning':False,'basis':'Retained prior fixed setting; not chosen from this dev result.'},indent=2))
checks={str(p.relative_to(run)):hashlib.sha256(p.read_bytes()).hexdigest() for p in run.rglob('*') if p.is_file()}
(run/'checksums.json').write_text(json.dumps(checks,indent=2))
archive=root/'utility_results_bf16_a100.zip'
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
    for p in run.rglob('*'):
        if p.is_file(): z.write(p,p.relative_to(run))
print('ALL DONE: BF16 2172/2172, DEV 1005/1005. Download',archive,flush=True)
