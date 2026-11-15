"""Small helpers shared by all scripts (loading files, building selector inputs)."""
import json
from pathlib import Path

DATA_DIR = Path("data/processed")


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def load_candidates(split, data_dir=DATA_DIR):
    """paper_id -> list of candidate dicts (document order, captions last)."""
    return {d["paper_id"]: d["candidates"] for d in read_jsonl(Path(data_dir) / f"candidates_{split}.jsonl")}


def load_questions(split, data_dir=DATA_DIR):
    return read_jsonl(Path(data_dir) / f"questions_{split}.jsonl")


def candidate_text(c, use_section=True):
    """Text shown to the selector for one candidate. Identical for every selector."""
    if use_section and c["type"] == "paragraph" and c["section"]:
        return f"{c['section']}: {c['text']}"
    return c["text"]
