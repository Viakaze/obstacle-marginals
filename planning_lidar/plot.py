#!/usr/bin/env python3
"""Draw the map handoff in Figure 1 and, with a supplied AV2 scene, the road view in Figure 4.

Source data for Figure 4 is derived from Argoverse 2 Sensor Dataset lidar scans
(Copyright 2018-2022 Argo AI, LLC; CC BY-NC-SA 4.0, https://creativecommons.org/licenses/by-nc-sa/4.0/),
decimated and transformed into the target frame. The plot renders the 3,510 points as vector paths.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
import numpy as np

METADATA = {"CreationDate": None, "ModDate": None}


def run(out: Path, scene: Path | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {"font.size": 9.5, "font.family": "DejaVu Sans", "pdf.fonttype": 42}
    )

    # Figure 1: map handoff schematic.
    fig, ax = plt.subplots(figsize=(4.6, 1.48))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    boxes = [
        (
            0.006,
            0.298,
            "Map writer",
            "History + geometry\nJoint object posterior",
            "#e1f1ec",
        ),
        (0.351, 0.298, "Handoff", "Object marginals\n+ query cutoffs", "#e5eff7"),
        (
            0.696,
            0.298,
            "Planner",
            "New return updates\nCertify or fetch gate",
            "#f6eada",
        ),
    ]
    for x, w, title, body, color in boxes:
        ax.add_patch(
            FancyBboxPatch(
                (x + 0.004, 0.28),
                w - 0.008,
                0.65,
                boxstyle="round,pad=0.004,rounding_size=0.025",
                ec="#50646b",
                fc=color,
                lw=0.9,
            )
        )
        ax.text(
            x + w / 2, 0.765, title, ha="center", va="center", weight="bold", size=10.5
        )
        ax.text(
            x + w / 2, 0.465, body, ha="center", va="center", size=8.4, linespacing=1.38
        )
    for x0, x1 in ((0.308, 0.347), (0.653, 0.692)):
        ax.annotate(
            "",
            (x1, 0.605),
            (x0, 0.605),
            arrowprops={"arrowstyle": "->", "color": "#263a40", "lw": 1.25},
        )
    ax.plot(
        [0.845, 0.845, 0.155],
        [0.275, 0.155, 0.155],
        color="#6a563e",
        lw=0.95,
        solid_capstyle="butt",
    )
    ax.annotate(
        "",
        (0.155, 0.275),
        (0.155, 0.155),
        arrowprops={
            "arrowstyle": "->",
            "color": "#6a563e",
            "lw": 0.95,
            "shrinkA": 0,
            "shrinkB": 0,
        },
    )
    ax.text(
        0.50,
        0.02,
        "An unresolved query incurs a round trip.",
        ha="center",
        va="bottom",
        size=8.6,
        color="#263a40",
    )
    fig.savefig(out / "fig1_handoff.pdf", bbox_inches="tight", pad_inches=0.02, metadata=METADATA)
    plt.close(fig)

    if scene is None:
        return
    s = json.loads(scene.read_text(encoding="utf-8"))

    # Figure 4: plan view of the first scheduled AV2 window.
    fig, ax = plt.subplots(figsize=(4.95, 2.38))
    cloud = np.array(s["cloud"])
    ax.scatter(cloud[:, 0], cloud[:, 1], s=0.60, c="#b0babd", alpha=0.78, lw=0)
    for _, (a, b, c, d) in enumerate(s["paths"]):
        if b == 30:
            ax.add_patch(
                Rectangle(
                    (a, c),
                    b - a,
                    d - c,
                    facecolor="#31836c",
                    edgecolor="#247259",
                    lw=0.75,
                    alpha=0.21,
                )
            )
            for x in (12, 20, 30):
                ax.plot([x, x], [c, d], color="#247259", lw=0.65)
    for x, y, l, w, ang in s["boxes"]:
        rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        poly = np.array([[-l, -w], [l, -w], [l, w], [-l, w]]) / 2 @ rot.T + [x, y]
        ax.add_patch(
            Polygon(poly, closed=True, fill=False, edgecolor="#ad4b2b", lw=1.35)
        )
    for x, y in s["returns"]:
        ax.plot([0, x], [0, y], color="#3c69a2", lw=0.75, alpha=0.74)
        ax.plot(x, y, ".", color="#183e75", ms=2.8)
    ax.plot(0, 0, "^", color="#162e3a", ms=4.6)
    ma = max(32, max((x[0] for x in s["returns"]), default=0))
    ax.set_xlim(-1.4, min(65, ma + 2))
    ax.set_ylim(-11, 11)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("Forward distance (m)", fontsize=9.5)
    ax.set_ylabel("Left (m)", fontsize=9.5)
    ax.tick_params(labelsize=8.8)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(
        handles=[
            Line2D(
                [],
                [],
                marker=".",
                ls="",
                color="#a2afb2",
                ms=6,
                label="Historical points",
            ),
            Line2D([], [], color="#ad4b2b", lw=1.4, label="Candidate boxes"),
            Line2D([], [], color="#3c69a2", lw=1.1, label="Matched beams"),
            Line2D([], [], lw=4.5, color="#5e9b84", label="Test corridors"),
        ],
        fontsize=8.6,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.32),
        frameon=False,
        columnspacing=1.4,
        handletextpad=0.45,
        labelspacing=0.35,
    )
    fig.savefig(out / "fig4_road_plan.pdf", bbox_inches="tight", pad_inches=0.04, metadata=METADATA)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", type=Path, help="scene.json from the planning_lidar data (Figure 4)")
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    run(args.out, args.scene)
