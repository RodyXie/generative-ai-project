"""Plot the paired QASPER development evidence and answer scores."""

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


METHODS = {"human": "Human-supervised selector", "utility_tau0.1": "Utility selector (τ = 0.1)"}
TEXT = "#205872"
FLOAT = "#ab3e28"
INK = "#152939"


def marker_area(count):
    return 10 + 12 * math.sqrt(count)


def read_scores(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = [
            row for row in csv.DictReader(file)
            if row["method"] in METHODS
        ]
    methods = {method: {} for method in METHODS}
    for row in rows:
        method, question = row["method"], row["question_id"]
        group = row["cites_float"]
        assert row["k"] == "3" and row["generator"] == "qwen2.5-7b+qlora-train-3"
        assert group in {"True", "False"} and question not in methods[method]
        x, y = (float(row[key]) for key in ("evidence_f1_percent", "answer_f1_percent"))
        assert 0 <= x <= 100 and 0 <= y <= 100
        methods[method][question] = (x, y, group == "True", row["paper_id"])
    human, utility = methods.values()
    assert len(human) == 1005
    assert {q: v[2:] for q, v in human.items()} == {q: v[2:] for q, v in utility.items()}
    assert sum(v[2] for v in human.values()) == 164
    return methods


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    methods = read_scores(args.csv)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": INK, "ytick.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 5.0), sharex=True, sharey=True)
    fig.subplots_adjust(left=.094, right=.976, bottom=.22, top=.775, wspace=.19)
    fig.text(.094, .94, "Evidence overlap and answer quality", fontsize=20, weight="bold")
    fig.text(.094, .881, "QASPER development set  ·  Same 1,005 questions per selector  ·  Top 3 passages",
             fontsize=10, color="#466173")

    for ax, (method, title) in zip(axes, METHODS.items(), strict=True):
        counts = Counter((x, y, cites) for x, y, cites, _ in methods[method].values())
        for cites, color in ((False, TEXT), (True, FLOAT)):
            coordinates = [(x, y, n) for (x, y, group), n in counts.items() if group == cites]
            x, y, n = zip(*coordinates, strict=True)
            ax.scatter(x, y, s=[marker_area(count) for count in n],
                       facecolors="none" if cites else color, edgecolors=color if cites else "none",
                       linewidths=.85 if cites else 0, alpha=.82 if cites else .45)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color=INK, pad=10)
        ax.set(xlim=(-6, 106), ylim=(-6, 106), xlabel="Evidence F1 (%)")
        ax.set_xticks(range(0, 101, 25))
        ax.set_yticks(range(0, 101, 25))
        ax.set_axisbelow(True)
        ax.grid(color="#e0e8ed", linewidth=.6)
        for spine in ax.spines.values():
            spine.set_color("#c7d6e0")
    axes[0].set_ylabel("Answer F1 (%)")
    handles = [
        Line2D([], [], marker="o", linestyle="none", color=TEXT,
               label="No figure/table cited (841)"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="none",
               markeredgecolor=FLOAT, label="Cites a figure/table (164)"),
    ]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.085, .074),
               frameon=False, ncol=2)
    fig.text(.094, .047, "Larger marks indicate more questions at the same scores within a group.",
             fontsize=9, color="#466173")
    fig.savefig(args.output, dpi=240, facecolor="white")


if __name__ == "__main__":
    main()
