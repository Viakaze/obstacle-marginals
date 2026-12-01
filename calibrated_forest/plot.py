"""Plot gate disagreements across range laws, thresholds, and occlusion strata."""

import argparse
import json
from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(data, destination):
    counts = json.loads(data.read_text())
    counts = [r for r in counts if r["order"] == "point_time"]
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(7.28, 2.72), gridspec_kw={"width_ratios": [1.1, 1.0]}
    )
    plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42})
    arms = [
        ("fitted", "KITTI fit (.20, .50 m)", "#903e28", "o", "-"),
        ("nominal", "Nominal (.25, .75 m)", "#15556d", "s", "--"),
        ("medium", "(.10, .75 m)", "#577d38", "^", "-."),
        ("sharp", "(.01, .75 m)", "#755394", "D", ":"),
    ]
    for name, label, color, marker, style in arms:
        rows = sorted(
            (r for r in counts if r["model"] == name and r["severity"] == "all"),
            key=lambda r: r["tau"],
        )
        left.plot(
            range(4),
            [1000 * r["differences"] / r["gates"] for r in rows],
            label=label,
            color=color,
            marker=marker,
            markersize=3.7,
            lw=1.25,
            ls=style,
            markerfacecolor="white",
            markeredgewidth=1.0,
        )
    left.set_xticks(range(4), ["1%", "5%", "10%", "20%"])
    left.set_xlabel("Collision-risk threshold")
    left.set_ylabel("Differences per 1,000 prefix gates")
    left.legend(
        loc="upper left",
        ncol=1,
        fontsize=6.4,
        frameon=False,
        handlelength=1.7,
        labelspacing=0.28,
        borderaxespad=0.18,
    )
    left.set_ylim(-0.2, 5.9)
    left.set_title("(a)  Threshold and range law", loc="left", fontsize=9, fontweight="semibold")
    fitted = {r["severity"]: r for r in counts if r["model"] == "fitted" and r["tau"] == 0.1}
    bands = ["none", "low", "dense"]
    for shift, y, den, color, label in [
        (-0.16, "differences", "gates", "#15556d", "All gates"),
        (0.16, "eligible_differences", "eligible_gates", "#bc6d47", "Initially agreeing"),
    ]:
        vals = [1000 * fitted[b][y] / fitted[b][den] for b in bands]
        bars = right.bar(np.arange(3) + shift, vals, width=0.30, color=color, label=label, zorder=3)
        for bar, b in zip(bars, bands):
            n = fitted[b][y]
            right.annotate(
                str(n),
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                xytext=(0, 2.5),
                textcoords="offset points",
                ha="center",
                fontsize=7,
                color=color,
            )
    right.legend(loc="upper left", fontsize=7, frameon=False, handlelength=1.2)
    right.set_xticks(
        range(3),
        [
            f"None\n{fitted['none']['windows']} windows",
            f"Below 25%\n{fitted['low']['windows']} windows",
            f"At least 25%\n{fitted['dense']['windows']} windows",
        ],
    )
    right.set_xlabel("Historical rays shared by multiple objects")
    right.set_title(
        "(b)  Occlusion at the fitted 10% gate", loc="left", fontsize=9, fontweight="semibold"
    )
    right.set_ylim(0, 11.3)
    right.set_ylabel("Differences per 1,000 prefix gates")
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#899197")
        ax.grid(axis="y", color="#e0e4e7", linewidth=0.6, zorder=0)
        ax.tick_params(labelsize=7, length=2.5, color="#899197")
        ax.xaxis.label.set_size(8)
        ax.yaxis.label.set_size(8)
    fig.subplots_adjust(left=0.075, right=0.992, top=0.89, bottom=0.245, wspace=0.32)
    fig.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("counts", type=Path, help="Path to gate_counts.json")
    parser.add_argument("pdf", type=Path, help="Output PDF path")
    args = parser.parse_args()
    render(args.counts, args.pdf)
