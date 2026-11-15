"""Build the shared candidate pool and question/evidence files for QASPER v0.3.

Outputs (in --out_dir, one set per split):
  candidates_<split>.jsonl  one line per paper: all candidates (paragraphs + captions)
  questions_<split>.jsonl   one line per question: text, references, evidence mapped to candidate ids
  prep_stats.json           counts for every split (mapping coverage, exclusions, etc.)

Candidate ids are "<paper_id>::p<k>" for paragraphs and "<paper_id>::c<k>" for captions.
Each candidate keeps `eval_string`, the exact string the official evaluator compares against
(raw paragraph text, or "FLOAT SELECTED: " + caption), so predicted evidence scores correctly.

Usage:
  python code/data_prep.py --raw_dir data/raw --out_dir data/processed
"""
import argparse
import json
import statistics
from pathlib import Path

FLOAT_PREFIX = "FLOAT SELECTED: "
SPLITS = ("train", "dev", "test")


def norm(text):
    """Collapse all whitespace. Used only for matching evidence to candidates."""
    return " ".join(text.split())


def answer_of(ans):
    """Answer string and type, following the official evaluator exactly."""
    if ans["unanswerable"]:
        return "Unanswerable", "none"
    if ans["extractive_spans"]:
        return ", ".join(ans["extractive_spans"]), "extractive"
    if ans["free_form_answer"]:
        return ans["free_form_answer"], "abstractive"
    if ans["yes_no"]:
        return "Yes", "boolean"
    if ans["yes_no"] is not None:
        return "No", "boolean"
    return None, None  # malformed annotation; the evaluator would raise on it


def build_candidates(paper_id, paper):
    """Paragraphs in document order, then captions. Empty texts are dropped and
    duplicate texts (within the same type) keep only their first occurrence."""
    cands, by_text = [], {"paragraph": {}, "caption": {}}
    n_par = 0
    n_sections = len(paper["full_text"])
    for s_idx, sec in enumerate(paper["full_text"]):
        for para in sec["paragraphs"]:
            key = norm(para)
            if not key or key in by_text["paragraph"]:
                continue
            cid = f"{paper_id}::p{n_par}"
            by_text["paragraph"][key] = cid
            cands.append({"id": cid, "type": "paragraph", "section": sec["section_name"] or "",
                          "section_idx": s_idx, "order": n_par, "text": para,
                          "eval_string": para})
            n_par += 1
    for k, fig in enumerate(paper["figures_and_tables"]):
        key = norm(fig["caption"])
        if not key or key in by_text["caption"]:
            continue
        cid = f"{paper_id}::c{k}"
        by_text["caption"][key] = cid
        cands.append({"id": cid, "type": "caption", "section": "", "section_idx": n_sections,
                      "order": n_par + k, "text": fig["caption"], "file": fig["file"],
                      "eval_string": FLOAT_PREFIX + fig["caption"]})
    # Relative position in the paper (0 = start, 1 = end) for later position analysis.
    for c in cands:
        c["position"] = c["order"] / max(1, n_par - 1) if c["type"] == "paragraph" else None
    return cands, by_text


def map_evidence(evidence, by_text, stats):
    """Map raw evidence strings to candidate ids. Float evidence maps only to captions,
    text evidence only to paragraphs. Returns (ids, fully_mapped)."""
    ids, n_mapped = [], 0
    for e in evidence:
        is_float = e.startswith(FLOAT_PREFIX)
        key = norm(e[len(FLOAT_PREFIX):] if is_float else e)
        table = by_text["caption" if is_float else "paragraph"]
        stats["evidence_strings"] += 1
        if key in table:
            n_mapped += 1
            stats["evidence_mapped"] += 1
            if table[key] not in ids:
                ids.append(table[key])
        else:
            stats["evidence_unmapped_float" if is_float else "evidence_unmapped_text"] += 1
    return ids, n_mapped == len(evidence)


def process_split(data, split, out_dir):
    stats = {k: 0 for k in (
        "papers", "questions", "annotations", "answerable_annotations",
        "answerable_nonempty_evidence", "eligible_annotations", "questions_with_eligible",
        "answerable_questions", "malformed_annotations", "evidence_strings", "evidence_mapped",
        "evidence_unmapped_text", "evidence_unmapped_float", "eval_string_exact_match",
        "questions_with_float_evidence")}
    n_cands, n_pars = [], []
    with open(out_dir / f"candidates_{split}.jsonl", "w") as fc, \
         open(out_dir / f"questions_{split}.jsonl", "w") as fq:
        for paper_id, paper in data.items():
            stats["papers"] += 1
            cands, by_text = build_candidates(paper_id, paper)
            eval_strings = {c["eval_string"] for c in cands}
            n_cands.append(len(cands))
            n_pars.append(sum(c["type"] == "paragraph" for c in cands))
            fc.write(json.dumps({"paper_id": paper_id, "title": paper["title"],
                                 "abstract": paper["abstract"], "candidates": cands}) + "\n")
            for qa in paper["qas"]:
                stats["questions"] += 1
                refs, any_eligible, any_answerable, any_float = [], False, False, False
                for ann in qa["answers"]:
                    stats["annotations"] += 1
                    a = ann["answer"]
                    answer, atype = answer_of(a)
                    if answer is None:
                        stats["malformed_annotations"] += 1
                        continue
                    ev = list(a["evidence"])
                    ids, full = map_evidence(ev, by_text, stats) if ev else ([], False)
                    stats["eval_string_exact_match"] += sum(e in eval_strings for e in ev)
                    any_float |= any(e.startswith(FLOAT_PREFIX) for e in ev)
                    eligible = atype != "none" and bool(ev) and full
                    if atype != "none":
                        any_answerable = True
                        stats["answerable_annotations"] += 1
                        stats["answerable_nonempty_evidence"] += bool(ev)
                    stats["eligible_annotations"] += eligible
                    any_eligible |= eligible
                    refs.append({"annotation_id": ann.get("annotation_id"), "answer": answer,
                                 "type": atype, "evidence": ev, "evidence_ids": ids,
                                 "eligible": eligible})
                stats["answerable_questions"] += any_answerable
                stats["questions_with_eligible"] += any_eligible
                stats["questions_with_float_evidence"] += any_float
                fq.write(json.dumps({"question_id": qa["question_id"], "paper_id": paper_id,
                                     "question": qa["question"], "has_float_evidence": any_float,
                                     "references": refs}) + "\n")
    stats["median_candidates_per_paper"] = statistics.median(n_cands)
    stats["max_candidates_per_paper"] = max(n_cands)
    stats["median_paragraphs_per_paper"] = statistics.median(n_pars)
    return stats


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw_dir", type=Path, default=Path("data/raw"))
    ap.add_argument("--out_dir", type=Path, default=Path("data/processed"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_stats = {}
    for split in SPLITS:
        path = args.raw_dir / f"qasper-{split}-v0.3.json"
        all_stats[split] = process_split(json.load(open(path)), split, args.out_dir)
        print(split, json.dumps(all_stats[split]))
    (args.out_dir / "prep_stats.json").write_text(json.dumps(all_stats, indent=2) + "\n")


if __name__ == "__main__":
    main()
