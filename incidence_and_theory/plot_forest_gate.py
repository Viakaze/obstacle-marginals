#!/usr/bin/env python3
"""Draw Figure 2 (fig2_forest_gate.pdf) from exact eight-world rational arithmetic."""

from __future__ import annotations

import argparse
from fractions import Fraction
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def risk(first_reading: str, observed_a: int | None) -> Fraction:
    a = b = Fraction(1, 2)
    c = Fraction(1, 40)

    def depth(near: int, far: int) -> str:
        return "near" if near else ("far" if far else "background")

    collision = mass = Fraction(0)
    for va, vb, vc in product((0, 1), repeat=3):
        weight = (a if va else 1 - a) * (b if vb else 1 - b) * (c if vc else 1 - c)
        if first_reading == depth(va, vb):
            weight *= 13
        if depth(vb, vc) == "far":
            weight *= 13
        if observed_a is not None and va == observed_a:
            weight *= 13
        mass += weight
        collision += vc * weight
    return collision / mass


def render(destination: Path) -> None:
    rows = [[risk(reading, z) for z in (None, 1)] for reading in ("far", "unpredicted")]
    assert rows == [
        [Fraction(5, 83), Fraction(2, 17)],
        [Fraction(7, 46), Fraction(7, 46)],
    ]
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}
    )
    fig, ax = plt.subplots(figsize=(3.53, 2.22))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    active = "#146459"
    muted = "#747c84"
    x_nodes = [0.085, 0.23, 0.375]
    ax.text(
        0.005,
        0.977,
        "Historical readings and retained paths",
        va="top",
        weight="bold",
        fontsize=8.3,
    )
    ax.text(0.532, 0.835, "Risk at handoff", ha="center", fontsize=7.3)
    ax.text(0.832, 0.835, "After hit on A", ha="center", fontsize=7.3)
    for y, case, values in zip([0.62, 0.27], ["far, far", "unused bin, far"], rows):
        for x1, x2, i in zip(x_nodes, x_nodes[1:], range(2)):
            neutral = case.startswith("unused") and i == 0
            ax.plot(
                [x1, x2],
                [y, y],
                color=muted if neutral else active,
                linestyle=(0, (1, 2)) if neutral else "-",
                linewidth=1.9,
                zorder=1,
            )
        ax.scatter(
            x_nodes,
            [y] * 3,
            s=164,
            facecolors="white",
            edgecolors=active,
            linewidth=1.15,
            zorder=2,
        )
        for x, letter in zip(x_nodes, "ABC"):
            ax.text(
                x,
                y,
                letter,
                ha="center",
                va="center",
                weight="bold",
                color=active,
                fontsize=7.1,
            )
        ax.text(0.23, y - 0.113, case, ha="center", fontsize=7.2)
        for x, r in zip([0.532, 0.832], values):
            ax.text(
                x,
                y + 0.025,
                f"{float(r):.1%}",
                ha="center",
                weight="bold",
                fontsize=9.6,
            )
            ax.text(
                x,
                y - 0.069,
                "hold" if r > Fraction(1, 10) else "release",
                ha="center",
                fontsize=7.3,
            )
    ax.text(
        0.005,
        0.015,
        "Solid edge: a retained interaction. Dotted: factorizes.",
        fontsize=7.1,
        color="#424951",
    )
    fig.subplots_adjust(left=0.03, right=0.98, top=0.985, bottom=0.025)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)
    print(f"Figure 2 rendered to {destination}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("destination", type=Path)
    render(p.parse_args().destination)
