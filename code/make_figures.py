"""Figures for the final report and poster, drawn from the saved analysis JSON files.

  fig_rq1_position.pdf   Answer-F1 by where the gold evidence sits, and by whether the
                         4k prefix cut it (from analysis_rq1.py output).
  fig_selectors.pdf      Recall@3 of each selector on text-only vs figure/table questions,
                         and the share of picks that are captions (from analysis_selectors.py).

Each entity keeps one colour in every figure. Re-run after the utility Answer-F1 arrives;
a utility bar is added to the RQ1 figure automatically when it is in the JSON.

Usage (from the project root):
  python code/make_figures.py --rq1 outputs/analysis/rq1_qlora.json \
      --selectors outputs/analysis/selectors_k3.json --out_dir outputs/figures
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SURFACE = "#ffffff"
INK = "#1a1a1a"
INK_2 = "#4d4d4d"
GRID = "#ebebeb"
# Nature-style palette, checked for colour-blind separation. Selectors get hue; the
# two full-text baselines are recessive greys; utility temperatures are one red ramp
# (darker = sharper target).
COLOR = {
    "human": "#3366B0",
    "utility": "#DC4A33",
    "bm25": "#00A087",
    "full4k": "#C9C9C9",
    "full16k": "#8C8C8C",
    "utility_tau0.1": "#92281A",
    "utility_tau0.3": "#DC4A33",
    "utility_tau1.0": "#EE9A84",
}
LABEL = {"human": "Human selector", "bm25": "BM25", "full4k": "Text prefix 4k",
         "full16k": "Text prefix 16k", "utility": "Utility selector",
         "utility_tau0.1": "Utility τ=0.1", "utility_tau0.3": "Utility τ=0.3",
         "utility_tau1.0": "Utility τ=1.0"}


def style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "font.size": 8, "axes.linewidth": 0.6, "axes.edgecolor": INK, "axes.labelcolor": INK,
        "xtick.color": INK, "ytick.color": INK, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "xtick.major.size": 0, "ytick.major.size": 3, "ytick.direction": "out",
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.5,
        "axes.axisbelow": True, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE, "legend.frameon": False, "pdf.fonttype": 42,
        "axes.titlesize": 8.5, "axes.titleweight": "bold",
    })


def bars(ax, groups, series, value, color_of, fmt="{:.0f}"):
    """Grouped bars with a 2px-like gap between bars and every value printed above its bar."""
    n = len(series)
    width = 0.8 / n
    for i, s in enumerate(series):
        xs = [g + (i - (n - 1) / 2) * width for g in range(len(groups))]
        ys = [value(s, g) for g in groups]
        ax.bar(xs, ys, width * 0.92, color=color_of(s), label=LABEL.get(s, s),
               edgecolor=SURFACE, linewidth=0)
        for x, y in zip(xs, ys):
            if y is not None:
                ax.text(x, y + 0.6, fmt.format(y), ha="center", va="bottom", fontsize=5.5, color=INK_2)
    ax.set_xticks(range(len(groups)))


def fig_rq1(path, out):
    r = json.loads(Path(path).read_text())
    g = r["groups"]
    series = [s for s in ["full4k", "full16k", "bm25", "utility", "human"] if s in r["conditions"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [5, 2]})
    pos = ["position: early", "position: middle", "position: late", "position: captions only"]
    bars(a, pos, series, lambda s, k: g[k][s], COLOR.get)
    a.set_xticklabels([f"{k.split(': ')[1].capitalize()}\n(n={g[k]['n']})" for k in pos])
    a.set_ylabel("Answer-F1")
    a.set_title("By position of the latest gold paragraph", loc="left")
    cov = ["gold fully inside full4k", "gold cut by full4k"]
    bars(b, cov, series, lambda s, k: g[k][s], COLOR.get)
    b.set_xticklabels([f"Inside 4k\n(n={g[cov[0]]['n']})", f"Cut by 4k\n(n={g[cov[1]]['n']})"])
    b.set_title("By 4k truncation of gold", loc="left")
    for ax in (a, b):
        ax.set_ylim(0, 62)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(*a.get_legend_handles_labels(), ncol=len(series), loc="lower center", fontsize=7)
    save(fig, out / "fig_rq1_position")


def fig_selectors(path, out):
    r = json.loads(Path(path).read_text())
    g = r["groups"]
    series = [s for s in ["bm25", "utility_tau1.0", "utility_tau0.3", "utility_tau0.1", "human"]
              if s in r["selectors"]]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [3, 2]})
    groups = ["text-only evidence", "cites figure/table", "position: captions only"]
    bars(a, groups, series, lambda s, k: g[k][s]["recall_at_k"], COLOR.get)
    a.set_xticklabels([f"{name}\n(n={g[k]['human']['n_recall']})" for name, k in
                       zip(["Text-only", "Cites fig./table", "Captions only"], groups)])
    a.set_ylabel(f"Recall@{r['k']} (%)")
    a.set_ylim(0, 80)
    a.set_title(f"Gold evidence recovered in the top {r['k']}", loc="left")
    groups_b = ["all", "cites figure/table"]
    bars(b, groups_b, series, lambda s, k: g[k][s]["pct_picks_caption"], COLOR.get)
    b.set_xticklabels(["All\nquestions", "Cites\nfig./table"])
    b.set_ylabel("Picks that are captions (%)")
    b.set_ylim(0, 25)
    b.set_title("How often a caption is picked", loc="left")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.legend(*a.get_legend_handles_labels(), ncol=len(series), loc="lower center", fontsize=7)
    save(fig, out / "fig_selectors")


def save(fig, stem):
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", stem.with_suffix(".pdf"))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rq1", default="outputs/analysis/rq1_qlora.json")
    ap.add_argument("--selectors", default="outputs/analysis/selectors_k3.json")
    ap.add_argument("--out_dir", type=Path, default=Path("outputs/figures"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    style()
    fig_rq1(args.rq1, args.out_dir)
    fig_selectors(args.selectors, args.out_dir)


if __name__ == "__main__":
    main()
