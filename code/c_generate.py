"""Pinned dev/test predictions and crash-safe resume. --prepare-only loads no model weights.

The held-out test split needs --split test --final-test and is meant to run once, after the protocol is frozen.
"""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
import os
from pathlib import Path
import platform
import re
import signal
import time

from common import write_jsonl
from c_preflight import load_dataset, load_selections, select_questions
from c_prompt import CONDITIONS, PROMPT_SHA256, PROMPT_VERSION, build_input, normalize_answer
from c_runtime import (PhaseMonitor, assert_contract, atomic_json, commit_record,
                       digest, export_records, file_hash, recover_journal, run_lock)

DEFAULT_MODEL = 'Qwen/Qwen2.5-7B-Instruct'
DEFAULT_REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'


def now():
    return datetime.now(timezone.utc).isoformat()


def resolve_settings(args):
    config = json.loads(args.config.read_text()) if args.config else {}
    allowed = {'schema_version', 'status', 'note', 'model', 'revision', 'dtype',
               'max_new_tokens', 'seed', 'prompt_sha256', 'transformers_version', 'tokenizers_version'}
    if set(config) - allowed or config.get('schema_version', 1) != 1:
        raise ValueError('Unknown config fields or unsupported config schema.')
    defaults = {'model': DEFAULT_MODEL, 'dtype': 'auto', 'max_new_tokens': 128, 'seed': 42}
    for key, default in defaults.items():
        supplied = getattr(args, key)
        if supplied is not None and key in config and supplied != config[key]:
            raise ValueError(f'--{key.replace("_", "-")} conflicts with the fixed config.')
        setattr(args, key, config.get(key, supplied if supplied is not None else default))
    if args.revision is not None and 'revision' in config and args.revision != config['revision']:
        raise ValueError('--revision conflicts with the fixed config.')
    args.revision = config.get('revision', args.revision)
    if not Path(args.model).is_dir():
        if args.revision is None and args.model == DEFAULT_MODEL:
            args.revision = DEFAULT_REVISION
        if not args.revision or not re.fullmatch(r'[a-fA-F0-9]{40}', args.revision):
            raise ValueError('Remote models require an immutable 40-character --revision; moving main/tags are refused.')
    if args.dtype not in ('auto', 'float16', 'bfloat16', 'float32'):
        raise ValueError('Unsupported dtype in config.')
    if not isinstance(args.max_new_tokens, int) or args.max_new_tokens <= 0 or not isinstance(args.seed, int):
        raise ValueError('Invalid generation settings in config.')
    if config.get('prompt_sha256', PROMPT_SHA256) != PROMPT_SHA256:
        raise ValueError('Prompt changed; deliberately update the config for new runs.')
    for key, package in [('transformers_version', 'transformers'), ('tokenizers_version', 'tokenizers')]:
        if key in config and version(package) != config[key]:
            raise ValueError(f'Config requires {package}=={config[key]}; installed {version(package)}.')
    return config


def tokenizer_identity(tokenizer):
    if not tokenizer.is_fast:
        raise ValueError('Use a fast tokenizer to fingerprint its serialized representation.')
    return {'class': type(tokenizer).__name__,
            'backend_sha256': digest(json.loads(tokenizer.backend_tokenizer.to_str())),
            'chat_template_sha256': digest(tokenizer.chat_template),
            'special_tokens_sha256': digest(tokenizer.special_tokens_map),
            'padding_side': tokenizer.padding_side, 'truncation_side': tokenizer.truncation_side,
            'eos_token_id': tokenizer.eos_token_id, 'pad_token_id': tokenizer.pad_token_id}


def load_model(torch, model_class, args, device):
    # Explicit placement avoids silently changing inference to CPU/disk offload.
    return model_class.from_pretrained(args.model, revision=args.revision,
        dtype=getattr(torch, args.dtype), local_files_only=args.local_files_only,
        use_safetensors=True, trust_remote_code=False,
        attn_implementation='sdpa', low_cpu_mem_usage=True, device_map={'': device}).eval()


def update_usage(manifest, records, device):
    phases = [p for attempt in manifest['attempts'] for p in attempt['phases']]
    manifest['generation_wall_seconds'] = sum(p['wall_seconds'] for p in phases if p['phase'] == 'generation')
    manifest['model_load_seconds'] = sum(p['wall_seconds'] for p in phases if p['phase'] == 'model_loading')
    manifest['successful_inference_seconds'] = sum(r['trace']['generation_seconds'] for r in records)
    if device == 'cuda':
        manifest['peak_allocated_bytes'] = max((p.get('peak_allocated_bytes', 0) for p in phases), default=0)
        manifest['peak_reserved_bytes'] = max((p.get('peak_reserved_bytes', 0) for p in phases), default=0)


def execute(args):
    if args.local_files_only:
        os.environ['HF_HUB_OFFLINE'] = '1'
    import torch
    import transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig, set_seed
    config = resolve_settings(args)
    device = args.device
    if device == 'auto':
        device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if not args.prepare_only and ((device == 'cuda' and not torch.cuda.is_available()) or
                                  (device == 'mps' and not torch.backends.mps.is_available())):
        raise ValueError(f'{device} is not available.')
    if args.dtype == 'auto':
        args.dtype = 'bfloat16' if device == 'cuda' and torch.cuda.is_bf16_supported() else 'float16' if device != 'cpu' else 'float32'
    if not args.prepare_only and device == 'cuda' and args.dtype == 'bfloat16' and not torch.cuda.is_bf16_supported():
        raise ValueError('GPU does not support bfloat16; create a separate float16 config/run.')
    split = getattr(args, 'split', 'dev')
    papers, all_questions = load_dataset(args.data_dir, split)
    selections = load_selections(args.selections, papers, all_questions, args.condition) if args.selections else {}
    questions = select_questions(all_questions, args.question_ids, args.data_dir / f'questions_{split}.jsonl')
    if args.limit and not args.longest_first:
        questions = questions[:args.limit]
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
        local_files_only=args.local_files_only, trust_remote_code=False)
    prepared = []
    qmap = {q['question_id']: q for q in all_questions}
    for q in questions:
        item = build_input(q, papers[q['paper_id']], args.condition, tokenizer, selections.get(q['question_id']), k=getattr(args, 'k', 3))
        item['has_float_evidence'] = q['has_float_evidence']
        item['prompt_tokens'] = len(tokenizer.apply_chat_template(
            item['messages'], tokenize=True, add_generation_prompt=True, return_dict=False))
        prepared.append(item)
    if args.longest_first:
        prepared.sort(key=lambda p: p['prompt_tokens'], reverse=True)
        if args.limit:
            prepared = prepared[:args.limit]
    gold_path = args.data_dir.parent / f'raw/qasper-{split}-v0.3.json'
    if not gold_path.exists():
        raise ValueError(f'Raw {split} gold must be next to processed data for coverage checks.')
    raw = json.loads(gold_path.read_text())
    gold_subset = {}
    wanted = {p['question_id'] for p in prepared}
    for pid, paper in raw.items():
        qas = [q for q in paper['qas'] if q['question_id'] in wanted]
        if qas:
            gold_subset[pid] = dict(paper, qas=qas)
    raw_ids = [q['question_id'] for p in raw.values() for q in p['qas']]
    if len(raw_ids) != len(all_questions) or set(raw_ids) != set(qmap):
        raise ValueError(f'Raw and processed {split} question coverage differs.')
    for paper in gold_subset.values():
        for q in paper['qas']:
            if q['question'] != qmap[q['question_id']]['question']:
                raise ValueError('Raw and processed question text differs.')
    data_paths = [args.data_dir / f'candidates_{split}.jsonl', args.data_dir / f'questions_{split}.jsonl', gold_path]
    source_names = ['c_generate.py', 'c_runtime.py', 'c_preflight.py', 'c_prompt.py', 'common.py']
    gpu_name = torch.cuda.get_device_name(0) if device == 'cuda' and torch.cuda.is_available() else None
    environment = {'python': platform.python_version(), 'torch': torch.__version__,
                   'transformers': transformers.__version__, 'tokenizers': version('tokenizers'),
                   'accelerate': version('accelerate'), 'cuda': torch.version.cuda,
                   'device': device, 'gpu_name': gpu_name, 'platform': platform.platform()}
    local_model = {str(p.relative_to(args.model)): file_hash(p)
                   for p in sorted(Path(args.model).rglob('*'))
                   if p.is_file() and p.suffix in ('.json', '.safetensors', '.bin', '.txt')} if Path(args.model).is_dir() else None
    comparison = {'model': args.model, 'revision': args.revision, 'local_model_files': local_model,
                  'dtype': args.dtype, 'tokenizer': tokenizer_identity(tokenizer),
                  'prompt_sha256': PROMPT_SHA256,
                  'generation': {'do_sample': False, 'num_beams': 1, 'max_new_tokens': args.max_new_tokens, 'seed': args.seed},
                  'environment': environment,
                  'data_sha256': {p.name: file_hash(p) for p in data_paths},
                  'code_sha256': {name: file_hash(Path(__file__).with_name(name)) for name in source_names}}
    if getattr(args, 'k', 3) != 3:
        comparison['retrieval_k'] = args.k
    if split != 'dev':
        comparison['split'] = split
    adapter = getattr(args, 'adapter', None)
    if adapter:
        adapter_files = sorted(path for path in Path(adapter).rglob('*') if path.is_file())
        if not adapter_files:
            raise ValueError('Adapter directory is empty.')
        comparison['adapter'] = str(adapter)
        comparison['adapter_sha256'] = {path.name: file_hash(path) for path in adapter_files}
    contract = {'comparison': comparison, 'condition': args.condition, 'prepared_sha256': digest(prepared),
                'ordered_question_ids': [p['question_id'] for p in prepared],
                'selection_sha256': file_hash(args.selections) if args.selections else None,
                'pilot_sha256': file_hash(args.question_ids) if args.question_ids else None,
                'config_sha256': file_hash(args.config) if args.config else None}
    if args.resume:
        if not (args.out_dir / 'run.json').exists():
            raise ValueError('--resume requires an existing run.json.')
    else:
        args.out_dir.mkdir(parents=True, exist_ok=False)
    with run_lock(args.out_dir):
        path = args.out_dir / 'run.json'
        if args.resume:
            manifest = json.loads(path.read_text())
            assert_contract(manifest, contract)
            if file_hash(args.out_dir / f'inputs_{split}.jsonl') != manifest['inputs_file_sha256']:
                raise ValueError('Saved prepared inputs were modified.')
            if file_hash(args.out_dir / f'gold_subset_{split}.json') != manifest['gold_subset_file_sha256']:
                raise ValueError(f'Saved {split} reference subset was modified.')
        else:
            write_jsonl(args.out_dir / f'inputs_{split}.jsonl', prepared)
            atomic_json(args.out_dir / f'gold_subset_{split}.json', gold_subset)
            manifest = {'schema_version': 2, 'status': 'prepared', 'created_at_utc': now(),
                        'split': split, 'condition': args.condition, 'num_questions': len(prepared),
                        'is_subset': len(prepared) < len(all_questions), 'draft_config': config,
                        'prompt_version': PROMPT_VERSION, 'resume_contract': contract,
                        'comparison_signature': comparison,
                        'inputs_file_sha256': file_hash(args.out_dir / f'inputs_{split}.jsonl'),
                        'gold_subset_file_sha256': file_hash(args.out_dir / f'gold_subset_{split}.json'),
                        'evidence_budget_scope': 'evidence only; excludes question, instructions, chat template and output',
                        'attempts': []}
            atomic_json(path, manifest)
        records, repaired_bytes = recover_journal(args.out_dir / f'records_{split}.jsonl', prepared)
        export_records(args.out_dir, args.condition, records, split)
        if args.prepare_only:
            print(json.dumps({'status': manifest['status'], 'questions': len(prepared),
                              'completed': len(records), 'max_prompt_tokens': max(p['prompt_tokens'] for p in prepared)}))
            return
        for previous in manifest['attempts']:
            if 'ended_at_utc' not in previous:
                previous['status'] = 'abandoned'
                manifest['telemetry_incomplete'] = True
        if len(records) == len(prepared):
            manifest['status'] = 'complete'
            manifest['completed_questions'] = len(records)
            update_usage(manifest, records, device)
            atomic_json(path, manifest)
            print('All questions are already committed; no model weights loaded.')
            return
        attempt = {'started_at_utc': now(), 'resumed_from_questions': len(records),
                   'repaired_uncommitted_bytes': repaired_bytes, 'phases': []}
        manifest['attempts'].append(attempt)
        save = lambda: atomic_json(path, manifest)

        def synchronize():
            if device == 'cuda':
                torch.cuda.synchronize()
            elif device == 'mps':
                torch.mps.synchronize()

        try:
            if device == 'cuda':
                manifest['gpu_total_memory_bytes'] = torch.cuda.get_device_properties(0).total_memory
            manifest['status'] = 'loading_model'
            save()
            load_phase = PhaseMonitor(torch, device, 'model_loading')
            try:
                with load_phase:
                    model = load_model(torch, AutoModelForCausalLM, args, device)
                    if getattr(args, 'adapter', None):
                        from peft import PeftModel
                        model = PeftModel.from_pretrained(model, args.adapter)
                    synchronize()
            finally:
                attempt['phases'].append(load_phase.report)
                save()
            base_model = model.get_base_model() if getattr(args, 'adapter', None) else model
            resolved_revision = getattr(base_model.config, '_commit_hash', None)
            if args.revision and resolved_revision and resolved_revision != args.revision:
                raise ValueError('Loaded model revision differs from pinned revision.')
            manifest['model_revision'] = resolved_revision
            context_limit = model.config.max_position_embeddings
            if any(p['prompt_tokens'] + args.max_new_tokens > context_limit for p in prepared):
                raise ValueError('Context overflow; implicit truncation is refused.')
            manifest.update(status='generating', context_limit=context_limit)
            save()
            gen_config = GenerationConfig(**{k: v for k, v in comparison['generation'].items() if k != 'seed'},
                eos_token_id=model.generation_config.eos_token_id,
                pad_token_id=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id)
            eos = gen_config.eos_token_id
            eos = set(eos if isinstance(eos, list) else [eos])
            generation_phase = PhaseMonitor(torch, device, 'generation')
            try:
                with generation_phase, (args.out_dir / f'records_{split}.jsonl').open('a') as journal:
                    for item in prepared[len(records):]:
                        set_seed((args.seed + int(digest(item['question_id'])[:8], 16)) % 2**32)
                        inputs = tokenizer.apply_chat_template(item['messages'], tokenize=True,
                            add_generation_prompt=True, return_dict=True, return_tensors='pt').to(device)
                        if inputs['input_ids'].shape[-1] != item['prompt_tokens']:
                            raise ValueError('Prompt differs from the prepared token count.')
                        synchronize()
                        started = time.perf_counter()
                        with torch.inference_mode():
                            output = model.generate(**inputs, generation_config=gen_config)
                        synchronize()
                        elapsed = time.perf_counter() - started
                        generated = output[0, inputs['input_ids'].shape[-1]:]
                        raw_answer = tokenizer.decode(generated, skip_special_tokens=True)
                        answer = normalize_answer(raw_answer)
                        stopped_on_eos = bool(len(generated) and int(generated[-1]) in eos)
                        trace = {'question_id': item['question_id'], 'raw_answer': raw_answer,
                            'generation_seconds': elapsed, 'prompt_tokens': item['prompt_tokens'],
                            'output_tokens': len(generated),
                            'hit_output_limit': len(generated) >= args.max_new_tokens and not stopped_on_eos,
                            'finish_reason': 'eos' if stopped_on_eos else 'length', 'empty_answer': not answer,
                            'has_float_evidence': item['has_float_evidence'],
                            'evidence_tokens': item['evidence_tokens'], 'candidate_ids': item['candidate_ids']}
                        row = {'question_id': item['question_id'], 'trace': trace,
                               'prediction': {'question_id': item['question_id'], 'predicted_answer': answer,
                                              'predicted_evidence': item['predicted_evidence']}}
                        commit_record(journal, row)
                        records.append(row)
                        manifest['completed_questions'] = len(records)
                        save()
                        print(f'{len(records)}/{len(prepared)} {item["question_id"]} {elapsed:.2f}s', flush=True)
                        del inputs, output, generated
            finally:
                attempt['phases'].append(generation_phase.report)
            manifest['status'] = 'complete'
            attempt['status'] = 'complete'
        except BaseException as exc:
            manifest['status'] = 'interrupted' if isinstance(exc, KeyboardInterrupt) else 'failed'
            attempt.update(status=manifest['status'], error=f'{type(exc).__name__}: {exc}')
            raise
        finally:
            attempt['ended_at_utc'] = now()
            manifest['completed_questions'] = len(records)
            export_records(args.out_dir, args.condition, records, split)
            update_usage(manifest, records, device)
            save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--condition', choices=CONDITIONS, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--data-dir', type=Path, default=Path('data/processed'))
    parser.add_argument('--selections', type=Path)
    parser.add_argument('--question-ids', type=Path)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--model')
    parser.add_argument('--revision')
    parser.add_argument('--device', choices=['auto', 'cuda', 'mps', 'cpu'], default='auto')
    parser.add_argument('--dtype', choices=['auto', 'float16', 'bfloat16', 'float32'])
    parser.add_argument('--max-new-tokens', type=int)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--longest-first', action='store_true')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--k', type=int, choices=(1, 3, 5), default=3)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--split', choices=('dev', 'test'), default='dev')
    parser.add_argument('--final-test', action='store_true',
                        help='Required with --split test: confirms the protocol is frozen and this is the single test run.')
    args = parser.parse_args()
    if args.split == 'test':
        if not args.final_test:
            parser.error('--split test requires --final-test (run only after the protocol is frozen).')
        if args.question_ids or args.limit or args.longest_first:
            parser.error('The test run covers every question; --question-ids/--limit/--longest-first are refused.')
    elif args.final_test:
        parser.error('--final-test applies only to --split test.')
    if args.limit is not None and args.limit <= 0:
        parser.error('--limit must be positive.')
    if args.question_ids and args.limit:
        parser.error('Do not combine a fixed pilot list with --limit.')
    if (args.condition in ('bm25', 'human', 'utility')) != bool(args.selections):
        parser.error('--selections is required only for bm25/human/utility.')
    if args.k != 3 and args.condition not in ('bm25', 'human', 'utility'):
        parser.error('--k applies only to bm25, human, and utility.')
    if args.out_dir.exists() and not args.resume:
        parser.error('Output directory exists. Use --resume for the exact same run, or choose a fresh directory.')

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}; committed questions can be resumed.')

    signal.signal(signal.SIGTERM, interrupt)
    try:
        execute(args)
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == '__main__':
    main()
