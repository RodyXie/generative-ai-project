"""QLoRA fine-tune using the existing prompt and evidence builder.

Training contexts are the ones already implemented in c_prompt.build_input:
full4k, and gold evidence for extractive or abstractive answers. BM25 is not a
training context. The prompt text is not modified. Dev selections are not read.

Run from the repository root. Preparing rows does not need a GPU. Training
requires CUDA.
"""
import argparse
import hashlib
import json
import os
import random
import shutil
import signal
import time
from pathlib import Path

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')

from common import read_jsonl
from c_prompt import PROMPT_SHA256, PROMPT_VERSION, build_input

GOLD_TYPES = ('extractive', 'abstractive')
MODEL = 'Qwen/Qwen2.5-7B-Instruct'
REVISION = 'a09a35458c702b33eeacc393d103063234e8bc28'


def load_train(data_dir):
    papers = {}
    for paper in read_jsonl(Path(data_dir) / 'candidates_train.jsonl'):
        if paper['paper_id'] in papers:
            raise ValueError(f"Duplicate paper: {paper['paper_id']}")
        papers[paper['paper_id']] = paper
    questions = read_jsonl(Path(data_dir) / 'questions_train.jsonl')
    if len({q['question_id'] for q in questions}) != len(questions):
        raise ValueError('Duplicate training question ids.')
    for question in questions:
        if question['paper_id'] not in papers:
            raise ValueError(f"Unknown paper for {question['question_id']}")
    return papers, questions


def target_answer(question):
    eligible = next((ref for ref in question['references'] if ref.get('eligible')), None)
    if eligible is not None:
        return eligible['answer'], eligible['type'], True
    if not question['references']:
        return None
    ref = question['references'][0]
    return ref['answer'], ref['type'], False


def training_rows(papers, questions, tokenizer):
    rows = []
    skipped_gold = 0
    for question in questions:
        target = target_answer(question)
        if target is None or not str(target[0]).strip():
            continue
        answer, answer_type, eligible = target
        paper = papers[question['paper_id']]
        full = build_input(question, paper, 'full4k', tokenizer)
        rows.append(row(question, 'full4k', full, answer))
        if eligible and answer_type in GOLD_TYPES:
            gold = build_input(question, paper, 'oracle', tokenizer)
            if gold['candidate_ids']:
                rows.append(row(question, 'gold', gold, answer))
            else:
                skipped_gold += 1
        elif answer_type not in GOLD_TYPES or not eligible:
            skipped_gold += 1
    return rows, skipped_gold


def row(question, context, built, answer):
    return {
        'question_id': question['question_id'],
        'paper_id': question['paper_id'],
        'context': context,
        'messages': built['messages'],
        'answer': answer,
        'evidence_tokens': built['evidence_tokens'],
    }


def completion(tokenizer, messages, answer):
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
    answer_ids = tokenizer.encode(answer, add_special_tokens=False)
    if not prompt_ids or not answer_ids:
        raise ValueError('Empty prompt or answer tokenization.')
    if tokenizer.encode(prompt + answer, add_special_tokens=False) != prompt_ids + answer_ids:
        raise ValueError('Answer token boundary changed.')
    eos = tokenizer.eos_token_id
    input_ids = prompt_ids + answer_ids + ([eos] if eos is not None else [])
    labels = [-100] * len(prompt_ids) + answer_ids + ([eos] if eos is not None else [])
    return input_ids, labels


def write_rows(path, rows, skipped_gold):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w') as stream:
        for item in rows:
            stream.write(json.dumps(item, ensure_ascii=False) + '\n')
    counts = {
        'rows': len(rows),
        'full4k': sum(item['context'] == 'full4k' for item in rows),
        'gold': sum(item['context'] == 'gold' for item in rows),
        'skipped_without_gold_context': skipped_gold,
        'prompt_version': PROMPT_VERSION,
        'prompt_sha256': PROMPT_SHA256,
    }
    path.with_name('train_counts.json').write_text(json.dumps(counts, indent=2) + '\n')
    return counts


def training_order(rows, seed, longest, limit):
    rng = random.Random(seed)
    order = rows[:]
    rng.shuffle(order)
    if longest:
        order.sort(key=lambda item: item['evidence_tokens'], reverse=True)
    if limit:
        order = order[:limit]
    return order


def order_sha256(order):
    keys = [{'question_id': item['question_id'], 'context': item['context']} for item in order]
    payload = json.dumps(keys, ensure_ascii=False, separators=(',', ':')).encode()
    return hashlib.sha256(payload).hexdigest()


def checkpoint_dir(out_dir):
    """Prefer the published checkpoint. A crashed publish leaves checkpoint.bak."""
    published = Path(out_dir) / 'checkpoint'
    backup = Path(out_dir) / 'checkpoint.bak'
    if (published / 'checkpoint.json').is_file():
        return published
    if (backup / 'checkpoint.json').is_file():
        return backup
    return None


def read_checkpoint(out_dir):
    path = checkpoint_dir(out_dir)
    if path is None:
        return None
    return json.loads((path / 'checkpoint.json').read_text()), path


def resume_completed(saved, order, args):
    if saved.get('prompt_sha256') != PROMPT_SHA256:
        raise ValueError('Checkpoint was trained with a different prompt.')
    if saved.get('seed') != args.seed or saved.get('lora_r') != args.lora_r or saved.get('lora_alpha') != args.lora_alpha:
        raise ValueError('Checkpoint seed or LoRA shape does not match this run.')
    if saved.get('lr') != args.lr or saved.get('grad_accum') != args.grad_accum or saved.get('max_length') != args.max_length:
        raise ValueError('Checkpoint optimizer settings do not match this run.')
    if saved.get('longest') != bool(args.longest) or saved.get('limit') != args.limit:
        raise ValueError('Checkpoint row order settings do not match this run.')
    if saved.get('rows') != len(order) or saved.get('order_sha256') != order_sha256(order):
        raise ValueError('Checkpoint row order does not match this dataset.')
    completed = saved.get('completed')
    if not isinstance(completed, int) or not 0 < completed <= len(order):
        raise ValueError('Checkpoint completed count is invalid.')
    if completed % args.grad_accum != 0 and completed != len(order):
        raise ValueError('Checkpoint stops in the middle of a gradient accumulation.')
    return completed


def finalize_from_checkpoint(args, saved, saved_dir):
    adapter = args.out_dir / 'adapter'
    if adapter.exists():
        shutil.rmtree(adapter)
    shutil.copytree(saved_dir, adapter, ignore=shutil.ignore_patterns('checkpoint.json', 'optimizer.pt'))
    manifest = {
        'model': saved.get('model') or args.model,
        'revision': saved.get('revision') or args.revision,
        'prompt_sha256': PROMPT_SHA256,
        'prompt_version': PROMPT_VERSION,
        'rows': saved['rows'],
        'optimizer_steps': saved['optimizer_steps'],
        'lora_r': saved['lora_r'],
        'lora_alpha': saved['lora_alpha'],
        'optimizer': saved.get('optimizer'),
        'lr': saved['lr'],
        'grad_accum': saved['grad_accum'],
        'max_length': saved['max_length'],
        'seed': saved['seed'],
        'evidence_budget': 4096,
        'contexts': ['full4k', 'gold'],
        'peak_allocated_gib': saved.get('peak_allocated_gib'),
        'seconds': saved.get('seconds'),
    }
    (args.out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2), flush=True)


def publish_directory(temporary, destination):
    backup = destination.with_name(destination.name + '.bak')
    if backup.exists():
        shutil.rmtree(backup)
    if destination.exists():
        destination.rename(backup)
    temporary.rename(destination)
    if backup.exists():
        shutil.rmtree(backup)


def train(args, rows):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit('QLoRA training needs CUDA. This machine has no NVIDIA GPU.')
    order = training_order(rows, args.seed, args.longest, args.limit)
    saved_pair = read_checkpoint(args.out_dir) if args.resume else None
    saved = saved_pair[0] if saved_pair else None
    saved_dir = saved_pair[1] if saved_pair else None
    completed = resume_completed(saved, order, args) if saved else 0
    if completed == len(order):
        finalize_from_checkpoint(args, saved, saved_dir)
        print(f'Checkpoint already covers all {len(order)} rows.', flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=False,
        local_files_only=args.local_files_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    quant = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, revision=args.revision, quantization_config=quant,
        use_safetensors=True, trust_remote_code=False, device_map={'': 0},
        local_files_only=args.local_files_only)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    if saved_dir:
        model = PeftModel.from_pretrained(model, saved_dir, is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias='none',
            task_type='CAUSAL_LM', target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']))
    model.train()
    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(
            (p for p in model.parameters() if p.requires_grad), lr=args.lr)
        optimizer_name = 'adamw8bit'
    except Exception:
        opt = torch.optim.AdamW(
            (p for p in model.parameters() if p.requires_grad), lr=args.lr)
        optimizer_name = 'adamw'
    if saved and (saved_dir / 'optimizer.pt').is_file():
        try:
            state = torch.load(saved_dir / 'optimizer.pt', map_location='cpu', weights_only=False)
        except TypeError:
            state = torch.load(saved_dir / 'optimizer.pt', map_location='cpu')
        opt.load_state_dict(state)
    elif saved:
        raise ValueError('Checkpoint is missing optimizer.pt.')
    step = saved['optimizer_steps'] if saved else 0
    peak = float(saved.get('peak_allocated_gib') or 0) * 2**30 if saved else 0
    opt.zero_grad(set_to_none=True)
    started = time.perf_counter()
    seconds_before = float(saved.get('seconds') or 0) if saved else 0
    stable = completed
    last_saved = completed
    stop = {'requested': False}

    def request_stop(signum, frame):
        stop['requested'] = True
        print(f'Received signal {signum}. Saving the last finished update.', flush=True)

    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)

    def save_checkpoint(done):
        nonlocal last_saved
        if done <= 0 or done == last_saved:
            return
        temporary = args.out_dir / 'checkpoint.tmp'
        if temporary.exists():
            shutil.rmtree(temporary)
        temporary.mkdir(parents=True)
        model.save_pretrained(temporary)
        tokenizer.save_pretrained(temporary)
        torch.save(opt.state_dict(), temporary / 'optimizer.pt')
        document = {
            'completed': done,
            'optimizer_steps': step,
            'prompt_sha256': PROMPT_SHA256,
            'prompt_version': PROMPT_VERSION,
            'rows': len(order),
            'order_sha256': order_sha256(order),
            'seed': args.seed,
            'lora_r': args.lora_r,
            'lora_alpha': args.lora_alpha,
            'lr': args.lr,
            'grad_accum': args.grad_accum,
            'max_length': args.max_length,
            'longest': bool(args.longest),
            'limit': args.limit,
            'optimizer': optimizer_name,
            'model': args.model,
            'revision': args.revision,
            'peak_allocated_gib': peak / 2**30,
            'seconds': seconds_before + time.perf_counter() - started,
        }
        (temporary / 'checkpoint.json').write_text(json.dumps(document, indent=2) + '\n')
        publish_directory(temporary, args.out_dir / 'checkpoint')
        last_saved = done
        print(f'checkpoint {done}/{len(order)}', flush=True)

    if completed:
        print(f'Resuming at row {completed + 1}/{len(order)}.', flush=True)
    for index, item in enumerate(order, start=1):
        if index <= completed:
            continue
        input_ids, labels = completion(tokenizer, item['messages'], item['answer'])
        if len(input_ids) > args.max_length:
            keep = args.max_length
            answer_len = sum(label != -100 for label in labels)
            prompt_keep = keep - answer_len
            if prompt_keep < 1:
                raise ValueError('Answer is longer than max length.')
            input_ids = input_ids[-keep:]
            labels = labels[-keep:]
            if sum(label != -100 for label in labels) != answer_len:
                raise ValueError('Truncation removed answer tokens.')
        batch = torch.tensor([input_ids], device='cuda')
        label = torch.tensor([labels], device='cuda')
        loss = model(input_ids=batch, labels=label).loss / args.grad_accum
        loss.backward()
        if index % args.grad_accum == 0 or index == len(order):
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            stable = index
        peak = max(peak, torch.cuda.max_memory_allocated())
        if args.progress_every and (index == 1 or index % args.progress_every == 0):
            print(
                f'{index}/{len(order)} {item["context"]} evidence {item["evidence_tokens"]} '
                f'seq {len(input_ids)} steps {step} peak_gib {peak / 2**30:.2f}',
                flush=True)
        due = stable and args.save_every and stable % args.save_every == 0
        if due or (stop['requested'] and stable != last_saved):
            save_checkpoint(stable)
        if stop['requested']:
            print(f'Stopped after row {stable}/{len(order)}. Resume with --resume.', flush=True)
            return
    model.save_pretrained(args.out_dir / 'adapter')
    tokenizer.save_pretrained(args.out_dir / 'adapter')
    manifest = {
        'model': args.model,
        'revision': getattr(model.get_base_model().config, '_commit_hash', None) or args.revision,
        'prompt_sha256': PROMPT_SHA256,
        'prompt_version': PROMPT_VERSION,
        'rows': len(order),
        'optimizer_steps': step,
        'lora_r': args.lora_r,
        'lora_alpha': args.lora_alpha,
        'optimizer': optimizer_name,
        'lr': args.lr,
        'grad_accum': args.grad_accum,
        'max_length': args.max_length,
        'seed': args.seed,
        'evidence_budget': 4096,
        'contexts': ['full4k', 'gold'],
        'peak_allocated_gib': peak / 2**30,
        'seconds': seconds_before + time.perf_counter() - started,
    }
    (args.out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps(manifest, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('data/processed'))
    parser.add_argument('--out-dir', type=Path, default=Path('outputs/c/qlora'))
    parser.add_argument('--model', default=MODEL)
    parser.add_argument('--revision', default=REVISION)
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--limit', type=int)
    parser.add_argument('--longest', action='store_true',
                        help='Train the longest evidence rows first. Use with --limit 1 as the memory probe.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lora-r', type=int, default=16)
    parser.add_argument('--lora-alpha', type=int, default=32)
    parser.add_argument('--grad-accum', type=int, default=8)
    parser.add_argument('--max-length', type=int, default=5120)
    parser.add_argument('--progress-every', type=int, default=20)
    parser.add_argument('--save-every', type=int, default=80,
                        help='Save a resumable adapter after this many finished rows. Must be a multiple of --grad-accum.')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--local-files-only', action='store_true')
    args = parser.parse_args()
    if args.save_every <= 0 or args.save_every % args.grad_accum != 0:
        parser.error('--save-every must be a positive multiple of --grad-accum.')
    if (args.out_dir / 'manifest.json').is_file():
        parser.error('This run already has manifest.json.')
    if args.resume and checkpoint_dir(args.out_dir) is None:
        parser.error('--resume requires checkpoint/checkpoint.json in the output directory.')
    if args.out_dir.exists() and any(args.out_dir.iterdir()) and not args.prepare_only and not args.resume:
        parser.error('Output directory is not empty. Choose a fresh directory, or pass --resume.')
    papers, questions = load_train(args.data_dir)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        args.model, revision=args.revision, trust_remote_code=False,
        local_files_only=args.local_files_only)
    rows, skipped = training_rows(papers, questions, tokenizer)
    rng = random.Random(args.seed)
    rng.shuffle(rows)
    if not args.resume:
        counts = write_rows(args.out_dir / 'train_rows.jsonl', rows, skipped)
        print(json.dumps(counts, indent=2))
    if not args.prepare_only:
        train(args, rows)


if __name__ == '__main__':
    main()
