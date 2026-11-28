#!/usr/bin/env python3
"""Draw Figure 3 (fig3_score_hull.pdf) from exact rational arithmetic."""

import argparse
from fractions import Fraction as F
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon


def mechanism():
    prior = [F(k, 20) for k in (11, 1, 1, 7)]
    marginal_a = prior[2] + prior[3]
    marginal_b = prior[1] + prior[3]
    points = []
    for indices in ([0], [2, 3], [1]):
        weights = [
            (marginal_a if i // 2 else 1 - marginal_a)
            * (marginal_b if i % 2 else 1 - marginal_b)
            for i in indices
        ]
        mass = sum(weights)
        x = sum(w * (i % 2) for w, i in zip(weights, indices)) / mass
        y = sum(prior[i] * ((i % 2) - F(1, 10)) for i in indices) / mass
        points.append((x, y))
    neg = points[0]
    cuts = [
        (neg[0] * pos[1] - pos[0] * neg[1]) / (pos[1] - neg[1]) for pos in points[1:]
    ]
    assert points == [(F(0), -F(11, 72)), (F(2, 5), F(31, 40)), (F(1), F(3, 16))]
    assert cuts == [F(11, 167), F(22, 49)]
    assert cuts[0] < F(1, 10) < cuts[1]
    return points, cuts


def render(destination: Path) -> None:
    points, cuts = mechanism()
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}
    )
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(-0.027, 1.06)
    ax.set_ylim(-0.21, 0.86)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", ".25", ".50", ".75", "1"])
    ax.set_yticks([0, 0.4, 0.8], ["0", ".4", ".8"])
    ax.set_xlabel("Collision probability from the projected map", fontsize=8)
    ax.set_ylabel("Joint signed score", fontsize=8)
    vertices = [(float(x), float(y)) for x, y in points]
    ax.add_patch(
        Polygon(vertices, closed=True, facecolor="#d5e7e3", edgecolor="#165c60", lw=1.4)
    )
    ax.axhline(0, lw=0.8, color="#383c3e")
    ax.scatter(*zip(*vertices), color="#165c60", s=17, zorder=3)
    for (x, y), name, (dx, dy) in zip(
        vertices, ["background", "near A", "far B"], [(8, -2), (7, 0), (8, 9)]
    ):
        ax.annotate(
            name,
            (x, y),
            xytext=(dx, dy),
            textcoords="offset points",
            ha=("right" if name == "far B" else "left"),
            va="center",
            fontsize=7.5,
        )
    for idx, frac in enumerate(cuts):
        x = float(frac)
        ax.plot(
            x,
            0,
            marker="o",
            markerfacecolor="white",
            markeredgecolor="#893f25",
            ms=4.2,
            zorder=4,
        )
        ax.annotate(
            ("$t_R$", "$t_H$")[idx],
            (x, 0),
            xytext=(0, 8 if idx == 1 else 11),
            textcoords="offset points",
            ha="center",
            color="#71371f",
            fontsize=8,
        )
    fig.subplots_adjust(left=0.17, right=0.97, bottom=0.22, top=0.97)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"Figure 3 rendered to {destination} (t_R={cuts[0]}, t_H={cuts[1]})")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    render(p.parse_args().destination)
