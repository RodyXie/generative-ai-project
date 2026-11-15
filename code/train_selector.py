"""Shared evidence-selector trainer (used for BOTH the human and the utility selector).

The two selectors must differ only in --targets. Everything else (model, loss, data,
hyperparameters, candidate sampling, input formatting) comes from this one script.

Model : cross-encoder scoring (question, candidate) pairs, init from
        cross-encoder/ms-marco-MiniLM-L-6-v2 (one output logit).
Loss  : listwise KL( t || softmax(scores) ) over one paper's candidates for one question,
        where t is read from the targets file ({candidate_id: prob}, missing = 0).

After training, the model scores every candidate for every question in --predict_split
(all questions, including unanswerable ones) and writes
  selections_<name>_<split>.jsonl : {"question_id", "paper_id", "method", "ranked_ids", "scores"}
with the top --save_top candidates in score order.

Usage:
  python code/train_selector.py --targets data/processed/targets_human_train.jsonl --name human
  python code/train_selector.py --targets data/processed/targets_utility_train.jsonl --name utility
Smoke test:
  python code/train_selector.py --targets ... --name smoke --limit 40 --predict_limit 40 --epochs 1
"""
import argparse
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import candidate_text, load_candidates, load_questions, read_jsonl, write_jsonl


def pick_device(name):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def score(model, tok, question, texts, device, max_len, chunk=None):
    """Logits for (question, text) pairs. chunk=None keeps the graph for training."""
    if chunk is None:
        enc = tok([question] * len(texts), texts, truncation="only_second", max_length=max_len,
                  padding=True, return_tensors="pt").to(device)
        return model(**enc).logits.squeeze(-1)
    out = []
    for i in range(0, len(texts), chunk):
        part = texts[i:i + chunk]
        enc = tok([question] * len(part), part, truncation="only_second", max_length=max_len,
                  padding=True, return_tensors="pt").to(device)
        out.append(model(**enc).logits.squeeze(-1).float().cpu())
    return torch.cat(out)


def sample_candidates(cands, targets, max_cands, rng):
    """Keep every candidate with nonzero target, fill up with random others; renormalize.

    Dense targets (e.g. utility = softmax over all candidates) can have more than
    max_cands nonzero entries; then keep the max_cands highest-target candidates.
    Sparse human targets (at most 20 positives) never reach that branch, so their
    sampling, including the random draws, is unchanged.
    """
    pos = [c for c in cands if targets.get(c["id"], 0) > 0]
    neg = [c for c in cands if targets.get(c["id"], 0) <= 0]
    if max_cands and len(pos) > max_cands:
        pos = sorted(pos, key=lambda c: targets[c["id"]], reverse=True)[:max_cands]
        neg = []
    elif max_cands and len(pos) + len(neg) > max_cands:
        neg = rng.sample(neg, max(0, max_cands - len(pos)))
    chosen = pos + neg
    t = torch.tensor([targets.get(c["id"], 0.0) for c in chosen], dtype=torch.float)
    return chosen, t / t.sum()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", type=Path, required=True)
    ap.add_argument("--name", required=True, help="e.g. human / utility; used in output file names")
    ap.add_argument("--train_split", default="train")
    ap.add_argument("--predict_split", default="dev")
    ap.add_argument("--data_dir", type=Path, default=Path("data/processed"))
    ap.add_argument("--out_dir", type=Path, default=Path("outputs/selectors"))
    ap.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    ap.add_argument("--max_len", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--warmup", type=float, default=0.1)
    ap.add_argument("--grad_accum", type=int, default=4, help="questions per optimizer step")
    ap.add_argument("--max_cands", type=int, default=64, help="candidates per question during training")
    ap.add_argument("--no_section", action="store_true", help="do not prefix section names")
    ap.add_argument("--save_top", type=int, default=10)
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0, help="train on first N target questions (debug)")
    ap.add_argument("--predict_limit", type=int, default=0, help="predict first N questions (debug)")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = pick_device(args.device)
    use_section = not args.no_section
    run_dir = args.out_dir / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2))

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(args.model, num_labels=1).to(device)

    # ---------------- training ----------------
    cands = load_candidates(args.train_split, args.data_dir)
    qtext = {q["question_id"]: q["question"] for q in load_questions(args.train_split, args.data_dir)}
    rows = read_jsonl(args.targets)
    if args.limit:
        rows = rows[:args.limit]
    steps = (len(rows) * args.epochs + args.grad_accum - 1) // args.grad_accum
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * steps), steps)
    print(f"[{args.name}] device={device} train_questions={len(rows)} epochs={args.epochs} steps={steps}")

    log = []
    for epoch in range(args.epochs):
        model.train()
        order = list(range(len(rows)))
        rng.shuffle(order)
        total, t0 = 0.0, time.time()
        for i, idx in enumerate(order):
            r = rows[idx]
            chosen, t = sample_candidates(cands[r["paper_id"]], r["targets"], args.max_cands, rng)
            logits = score(model, tok, qtext[r["question_id"]],
                           [candidate_text(c, use_section) for c in chosen], device, args.max_len)
            logp = F.log_softmax(logits.float(), dim=-1)
            loss = F.kl_div(logp, t.to(device), reduction="sum")  # KL(t || p)
            (loss / args.grad_accum).backward()
            total += loss.item()
            if (i + 1) % args.grad_accum == 0 or i + 1 == len(order):
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad()
            if (i + 1) % 200 == 0:
                print(f"  epoch {epoch} {i + 1}/{len(order)} mean KL {total / (i + 1):.4f} "
                      f"({time.time() - t0:.0f}s)", flush=True)
        log.append({"epoch": epoch, "mean_train_kl": total / len(order), "seconds": time.time() - t0})
        print(f"[{args.name}] epoch {epoch} mean train KL {total / len(order):.4f} "
              f"({time.time() - t0:.0f}s)", flush=True)
    model.save_pretrained(run_dir / "model")
    tok.save_pretrained(run_dir / "model")
    (run_dir / "train_log.json").write_text(json.dumps(log, indent=2))

    # ---------------- prediction ----------------
    model.eval()
    pcands = load_candidates(args.predict_split, args.data_dir)
    questions = load_questions(args.predict_split, args.data_dir)
    if args.predict_limit:
        questions = questions[:args.predict_limit]
    out, t0 = [], time.time()
    with torch.no_grad():
        for q in questions:
            cs = pcands[q["paper_id"]]
            s = score(model, tok, q["question"], [candidate_text(c, use_section) for c in cs],
                      device, args.max_len, chunk=64)
            top = torch.argsort(s, descending=True)[:args.save_top].tolist()
            out.append({"question_id": q["question_id"], "paper_id": q["paper_id"], "method": args.name,
                        "ranked_ids": [cs[j]["id"] for j in top], "scores": [round(s[j].item(), 4) for j in top]})
    path = run_dir / f"selections_{args.name}_{args.predict_split}.jsonl"
    write_jsonl(path, out)
    print(f"[{args.name}] wrote {len(out)} selections to {path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
