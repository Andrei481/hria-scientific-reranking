"""Draw manuscript Figure 2 from the archived budget scores and paired contrasts."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, help="Directory containing budget_scores.csv and budget_audit.json")
    parser.add_argument("output", type=Path, help="Output figure PDF")
    args = parser.parse_args()
    with (args.results / "budget_scores.csv").open(newline="", encoding="utf-8") as source:
        rows = list(csv.DictReader(source))
    audit = json.loads((args.results / "budget_audit.json").read_text(encoding="utf-8"))

    plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6})
    fig = plt.figure(figsize=(5.4, 3.75), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=[1.55, 1])
    teal, rust = "#006c68", "#9b4524"
    for column, metric in enumerate(("R@20", "nDCG@20")):
        ax = fig.add_subplot(grid[0, column])
        for model, color, marker in (("GTE", teal, "s"), ("Llama", rust, "o")):
            scores = sorted((row for row in rows if row["dataset"] == "LitSearch"
                             and row["cohort"] == "retriever mean" and row["model"] == model
                             and row["metric"] == metric), key=lambda row: int(row["parents"]))
            budgets = [int(row["parents"]) for row in scores]
            means = [float(row["mean_percent"]) for row in scores]
            ax.plot(budgets, means, color=color, linewidth=1.2, marker=marker, markersize=3.5,
                    label=model, zorder=3)
            ax.errorbar(budgets[1:], means[1:], yerr=[float(row["seed_sd_pp"]) for row in scores[1:]],
                        fmt="none", ecolor=color, capsize=2, linewidth=0.8, zorder=3)
            ax.plot(budgets[0], means[0], marker=marker, color=color, markerfacecolor="white",
                    markersize=4, zorder=4)
        ax.set_title(f"{'A' if column == 0 else 'B'}   LitSearch {metric} (%)", loc="left", fontsize=9)
        ax.set_xticks([0, 10, 25, 50, 75, 100])
        ax.set_xlabel("DORIS-MAE parent queries")
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.grid(axis="y", alpha=0.2)
        if column == 0:
            ax.legend(loc="lower right", frameon=False, handlelength=1.4)

    ax = fig.add_subplot(grid[1, :])
    contrasts = (audit["litsearch_100_minus_25"]["GTE"], audit["csfcube_gte_100_minus_25"])
    for y, records in zip((1, 0), contrasts):
        record, = (item for item in records if item["metric"] == "R@20")
        effect, low, high = (100 * record[key] for key in ("delta", "ci95_low", "ci95_high"))
        ax.errorbar(effect, y, xerr=[[effect - low], [high - effect]], fmt="s", color=teal,
                    capsize=3, markersize=4, linewidth=1.3)
    ax.axvline(0, color="0.45", linewidth=0.8, linestyle="--")
    ax.grid(axis="x", alpha=0.2)
    ax.set_yticks([1, 0], ["LitSearch", "CSFCube"])
    ax.set_ylim(-0.55, 1.65)
    ax.set_xlim(-2, 12)
    ax.set_xticks(range(-2, 13, 2))
    ax.set_title("C   GTE Recall@20 gain from 25 to 100 parent queries", loc="left", fontsize=9)
    ax.set_xlabel("Paired difference (percentage points)")
    fig.savefig(args.output, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    main()
