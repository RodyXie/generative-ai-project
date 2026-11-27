"""Build the RQ3 annotation set: development questions where two selectors disagree most.

Ranks questions by top-k overlap between selector A and selector B (fewest shared
candidates first). Ties are broken by the absolute Answer-F1 gap when both score files
are given, else by the absolute Evidence-F1 gap. Takes the first --n questions, deals
them round-robin to the annotators, and writes:
  rq3_sheet.html   one card per question: question, reference answers, gold evidence,
                   each selector's top-k (gold marked), each generator answer and score;
  rq3_labels.csv   one row per (question, annotator) with empty label columns to fill.

--shared puts the first N questions on every annotator's list, so agreement can be
measured on them.

Usage (from the project root):
  python code/make_rq3_sheet.py \
      --a human=outputs/selectors/human/selections_human_dev.jsonl \
      --b utility=<utility selections> \
      --pred human=outputs/c/qlora-dev/human/predictions_human_dev.jsonl \
      --scores human=outputs/c/qlora-dev/human/scores_human_dev.jsonl \
      --out_dir outputs/rq3
"""
import argparse
import csv
import html
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent / "third_party"))
from common import load_candidates, load_questions, read_jsonl  # noqa: E402
from qasper_evaluator import paragraph_f1_score  # noqa: E402

ANNOTATORS = ["Yudi Guo", "Rody Xie", "Lanfang Hai"]
LABEL_COLUMNS = {
    "sufficient": "which top-k lets you answer the question: A / B / both / neither",
    "b_only_useful": "is any candidate picked only by B useful for the answer: yes / partly / no",
    "a_only_useful": "is any candidate picked only by A useful for the answer: yes / partly / no",
    "reason": "main cause of the disagreement: caption-or-table / missing-context / redundant / "
              "gold-incomplete / distractor / unanswerable / other",
    "notes": "free text",
}


def name_path(s):
    name, _, path = s.partition("=")
    if not path:
        raise argparse.ArgumentTypeError(f"expected name=path, got {s!r}")
    return name, Path(path)


def esc(s):
    return html.escape(str(s))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", type=name_path, required=True, help="name=selections.jsonl (usually human)")
    ap.add_argument("--b", type=name_path, required=True, help="name=selections.jsonl (usually utility)")
    ap.add_argument("--pred", type=name_path, action="append", default=[], help="name=predictions_*.jsonl")
    ap.add_argument("--scores", type=name_path, action="append", default=[], help="name=scores_*.jsonl")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--shared", type=int, default=0, help="first N questions go to every annotator")
    ap.add_argument("--data_dir", default="data/processed")
    ap.add_argument("--out_dir", type=Path, required=True)
    args = ap.parse_args()

    questions = {q["question_id"]: q for q in load_questions("dev", args.data_dir)}
    cands = load_candidates("dev", args.data_dir)
    lookup = {c["id"]: c for cs in cands.values() for c in cs}
    (na, pa), (nb, pb) = args.a, args.b
    top = {n: {r["question_id"]: r["ranked_ids"][:args.k] for r in read_jsonl(p)} for n, p in (args.a, args.b)}
    preds = {n: {r["question_id"]: r["predicted_answer"] for r in read_jsonl(p)} for n, p in args.pred}
    scores = {n: {r["question_id"]: r["answer_f1"] for r in read_jsonl(p)} for n, p in args.scores}

    def ev_f1(qid, name):
        pred = [lookup[i]["eval_string"] for i in top[name][qid]]
        return max(paragraph_f1_score(pred, r["evidence"]) for r in questions[qid]["references"])

    def gap(qid):
        if na in scores and nb in scores:
            return abs(scores[na][qid] - scores[nb][qid])
        return abs(ev_f1(qid, na) - ev_f1(qid, nb))

    overlap = {q: len(set(top[na][q]) & set(top[nb][q])) for q in questions}
    ranked = sorted(questions, key=lambda q: (overlap[q], -gap(q), q))[:args.n]
    assign = {}
    for i, q in enumerate(ranked):
        assign[q] = ANNOTATORS if i < args.shared else [ANNOTATORS[(i - args.shared) % len(ANNOTATORS)]]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "rq3_labels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["item", "question_id", "annotator", "overlap"] + list(LABEL_COLUMNS))
        for i, q in enumerate(ranked, 1):
            for who in assign[q]:
                w.writerow([i, q, who, overlap[q]] + [""] * len(LABEL_COLUMNS))

    cards = []
    for i, qid in enumerate(ranked, 1):
        q = questions[qid]
        gold = {e for r in q["references"] for e in r["evidence_ids"]}
        refs = "".join(f"<li><b>{esc(r['type'])}</b>: {esc(r['answer'] or '(no answer text)')}</li>"
                       for r in q["references"])
        cols = []
        for name in (na, nb):
            other = top[nb if name == na else na][qid]
            items = []
            for cid in top[name][qid]:
                c = lookup[cid]
                tags = (" <span class=gold>gold</span>" if cid in gold else "") + \
                       (" <span class=only>only here</span>" if cid not in other else "")
                where = "caption" if c["type"] == "caption" else f"{c['section'] or 'no section'} · pos {c['position']:.2f}"
                items.append(f"<li><div class=meta>{esc(cid.split('::')[1])} · {esc(where)}{tags}</div>"
                             f"<div class=text>{esc(c['text'])}</div></li>")
            ans = preds.get(name, {}).get(qid)
            score = scores.get(name, {}).get(qid)
            foot = ""
            if ans is not None:
                foot += f"<div class=ans><b>Generator answer:</b> {esc(ans)}</div>"
            if score is not None:
                foot += f"<div class=ans><b>Answer-F1:</b> {100 * score:.1f}</div>"
            cols.append(f"<div class=col><h3>{esc(name)} top-{args.k} · Evidence-F1 {100 * ev_f1(qid, name):.1f}</h3>"
                        f"<ol>{''.join(items)}</ol>{foot}</div>")
        missing = [e for e in sorted(gold) if e not in top[na][qid] and e not in top[nb][qid]]
        missing_html = "".join(f"<li><div class=meta>{esc(e.split('::')[1])}</div>"
                               f"<div class=text>{esc(lookup[e]['text'])}</div></li>" for e in missing)
        cards.append(
            f"<section id=q{i}><h2>{i}. {esc(q['question'])}</h2>"
            f"<div class=meta>{esc(qid)} · paper {esc(q['paper_id'])} · overlap {overlap[qid]}/{args.k} · "
            f"annotator: {esc(', '.join(assign[qid]))}</div>"
            f"<h4>Reference answers</h4><ul>{refs}</ul>"
            f"<div class=cols>{''.join(cols)}</div>"
            + (f"<details><summary>Gold evidence picked by neither ({len(missing)})</summary><ul>{missing_html}</ul></details>"
               if missing else "") + "</section>")

    guide = "".join(f"<li><b>{esc(k)}</b>: {esc(v)}</li>" for k, v in LABEL_COLUMNS.items())
    page = f"""<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>RQ3 annotation</title>
<style>
:root{{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--a:#2a78d6;--gold:#008300;--only:#eb6834}}
@media (prefers-color-scheme:dark){{:root{{--bg:#1a1a19;--ink:#f0efec;--ink2:#c3c2b7;--line:#3a3936;--a:#3987e5;--gold:#0ca30c;--only:#d95926}}}}
body{{background:var(--bg);color:var(--ink);font:14px/1.5 system-ui,sans-serif;margin:0 auto;max-width:1100px;padding:16px}}
section{{border-top:1px solid var(--line);padding:12px 0}} h2{{font-size:17px;margin:4px 0}}
h3{{font-size:13px;margin:0 0 6px;color:var(--a)}} h4{{margin:8px 0 2px;font-size:13px}}
.meta{{color:var(--ink2);font-size:12px}} .text{{margin:2px 0 8px}}
.cols{{display:grid;grid-template-columns:1fr 1fr;gap:16px}} @media (max-width:700px){{.cols{{grid-template-columns:1fr}}}}
.gold{{color:var(--gold);font-weight:600}} .only{{color:var(--only);font-weight:600}}
.ans{{font-size:13px;margin-top:4px}} ol,ul{{padding-left:20px}}
</style></head><body>
<h1>RQ3: where {esc(na)} and {esc(nb)} disagree</h1>
<p class=meta>{len(ranked)} development questions with the smallest top-{args.k} overlap. Fill one row per question
in <code>rq3_labels.csv</code>. Read the question and reference answers first, then both lists, then decide.</p>
<p>In the labels, <b>A = {esc(na)}</b> and <b>B = {esc(nb)}</b>.
<span class=gold>gold</span> marks a candidate cited by any reference; <span class=only>only here</span>
marks a candidate the other selector did not pick.</p>
<ul>{guide}</ul>
{''.join(cards)}
</body></html>"""
    (args.out_dir / "rq3_sheet.html").write_text(page)
    per = {a: sum(a in v for v in assign.values()) for a in ANNOTATORS}
    print(f"wrote {args.out_dir}/rq3_sheet.html and rq3_labels.csv; per annotator: {per}")


if __name__ == "__main__":
    main()
