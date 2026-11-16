"""Rank each dev question's in-paper candidates using BM25."""

import argparse
import re
from pathlib import Path

from rank_bm25 import BM25Okapi

from common import DATA_DIR, candidate_text, load_candidates, load_questions, write_jsonl


def tokenize(text):
    return re.findall(r"[^\W_]+", text.lower())


def select(candidates_by_paper, questions):
    indexes = {}
    for paper_id, candidates in candidates_by_paper.items():
        corpus = [tokenize(candidate_text(candidate)) for candidate in candidates]
        if any(corpus):
            indexes[paper_id] = BM25Okapi(corpus)

    for question in questions:
        paper_id = question["paper_id"]
        candidates = candidates_by_paper[paper_id]
        index = indexes.get(paper_id)
        scores = index.get_scores(tokenize(question["question"])) if index else [0.0] * len(candidates)
        # Ties keep the original document order.
        order = sorted(range(len(candidates)), key=lambda i: -scores[i])[:10]
        yield {
            "question_id": question["question_id"],
            "paper_id": paper_id,
            "method": "bm25",
            "ranked_ids": [candidates[i]["id"] for i in order],
            "scores": [float(scores[i]) for i in order],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=Path(
        "outputs/selectors/bm25/selections_bm25_dev.jsonl"
    ))
    args = parser.parse_args()
    candidates = load_candidates("dev", args.data_dir)
    questions = load_questions("dev", args.data_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output, list(select(candidates, questions)))


if __name__ == "__main__":
    main()
