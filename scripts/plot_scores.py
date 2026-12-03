"""Render the public/private comparison from archived Kaggle scores."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter, MultipleLocator

from inputs import EVIDENCE, ROOT, load_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "figures/leaderboard_transfer.png")
    args = parser.parse_args()
    rows = load_json(EVIDENCE / "scores.json")["submissions"]
    points = {row["file"]: (float(row["public_auc"]), float(row["private_auc"])) for row in rows}

    fig, ax = plt.subplots(figsize=(8.6, 4.9), layout="constrained")
    ink, gray = "#172b42", "#62758c"
    for late, color, marker, label in (
        (True, "#89a2b9", "o", "Late audit · 31"),
        (False, "#00756a", "D", "On-time · 8"),
    ):
        x, y = zip(*(points[row["file"]] for row in rows if row["late"] == late))
        ax.scatter(x, y, marker=marker, s=34 if late else 45, c=color, edgecolors="white",
                   linewidths=.7, alpha=.9, label=label, zorder=2 if late else 3)
    for name, label, offset, align in (
        ("late_J08_pairwise.csv", "J08 pairwise", (-25, 27), "right"),
        ("P01_open_stacks.csv", "P01 / P03", (24, 23), "left"),
        ("P02_ladder_cv_open.csv", "P02", (-12, -16), "right"),
        ("late_P01_extra_cells.csv", "Hard zone expansion", (-14, 21), "right"),
    ):
        ax.annotate(label, points[name], xytext=offset, textcoords="offset points", ha=align,
                    color=ink, va="center", fontsize=9,
                    arrowprops={"arrowstyle": "-", "color": gray, "lw": .75, "shrinkB": 5})
    ax.set(xlabel="Public ROC AUC", ylabel="Private ROC AUC", xlim=(.95032, .95413), ylim=(.94725, .94998))
    ax.set_title("Public AUC did not track the final ranking", loc="left", color=ink,
                 fontweight="bold", fontsize=16, pad=12)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MultipleLocator(.0005))
        axis.set_major_formatter(FormatStrFormatter("%.4f"))
        axis.label.set_color(ink)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    for spine in ("bottom", "left"):
        ax.spines[spine].set_color("#c9d4df")
    ax.tick_params(colors=gray, length=0, pad=6)
    ax.grid(color="#e9eef3", lw=.8)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", frameon=False, labelcolor=ink, fontsize=9)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output, dpi=170, facecolor="white")


if __name__ == "__main__":
    main()
