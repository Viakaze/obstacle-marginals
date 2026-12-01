"""Plot decision disagreement by occlusion, range likelihood, and corridor-risk threshold."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

BANDS = ("none", "low", "dense")
TAUS = (0.01, 0.05, 0.10, 0.20)
ARMS = {
    "fitted": (0.20, 0.50, "KITTI fit", "#973e2a", "o", "-"),
    "nominal": (0.25, 0.75, "Nominal", "#175975", "s", "--"),
    "medium": (0.10, 0.75, "10% uniform", "#527137", "^", "-."),
    "sharp": (0.01, 0.75, "1% uniform", "#795596", "D", ":"),
}


def read_counts(path):
    if path.is_dir():
        path = path / "gate_counts.json"
    return json.loads(path.read_text())


def build_rows(records):
    groups = {
        (r["severity"], r["model"], r["tau"]): r
        for r in records
        if r["order"] == "point_time"
    }
    additive = (
        "windows",
        "sweeps",
        "rays",
        "gates",
        "eligible_gates",
        "differences",
        "eligible_differences",
        "handoff_differences",
    )
    for arm in ARMS:
        for tau in TAUS:
            full = groups["all", arm, tau]
            for key in additive:
                assert sum(groups[band, arm, tau][key] for band in BANDS) == full[key]
    cells = []
    for band in BANDS:
        for arm, (eps, scale, *_) in ARMS.items():
            for tau in TAUS:
                r = groups[band, arm, tau]
                cells.append(
                    dict(
                        severity=band,
                        model=arm,
                        uniform_fraction=eps,
                        scale_m=scale,
                        tau=tau,
                        logs=r["logs"],
                        windows=r["windows"],
                        sweeps=r["sweeps"],
                        returns=r["rays"],
                        differing_sweeps_at_handoff=r["handoff_differences"],
                        all_prefix_differences=r["differences"],
                        all_prefix_gates=r["gates"],
                        initially_agree_prefix_differences=r["eligible_differences"],
                        initially_agree_prefix_gates=r["eligible_gates"],
                        initially_differ_prefix_differences=r["differences"]
                        - r["eligible_differences"],
                        initially_differ_prefix_gates=r["gates"] - r["eligible_gates"],
                        joint_only_release=r["joint_only_release"],
                        projected_only_release=r["projected_only_release"],
                    )
                )
    assert len(cells) == 48
    return cells


def plot(cells, destination):
    plt.rcParams.update(
        {"font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42}
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.30, 2.48), sharey=True)
    panels = ["No shared rays", "Below 25% shared", "At least 25% shared"]
    for ax, band, title, panel in zip(axes, BANDS, panels, "abc"):
        sel = [r for r in cells if r["severity"] == band]
        for name, (eps, scale, label, color, marker, style) in ARMS.items():
            rows = [r for r in sel if r["model"] == name]
            xs = [r["tau"] * 100 for r in rows]
            ys = [
                1000 * r["all_prefix_differences"] / r["all_prefix_gates"] for r in rows
            ]
            ax.plot(
                xs,
                ys,
                label=f"{label} ({eps:.2f}, {scale:.2f} m)",
                color=color,
                marker=marker,
                linestyle=style,
                markersize=3.9,
                lw=1.25,
                markerfacecolor="white",
                markeredgewidth=0.9,
                zorder=3,
            )
        ax.set_title(
            f"({panel})  {title}", loc="left", fontsize=8.2, fontweight="bold", pad=6
        )
        ax.text(
            0.02,
            0.96,
            f"{sel[0]['windows']} windows",
            transform=ax.transAxes,
            ha="left",
            va="top",
            size=7,
            color="#54616a",
        )
        if band == "none":
            n_settings = len(sel)
            tot_diffs = sum(r["all_prefix_differences"] for r in sel)
            gate_counts = {r["all_prefix_gates"] for r in sel}
            if tot_diffs == 0 and len(gate_counts) == 1:
                ax.text(
                    0.52,
                    0.43,
                    f"All {n_settings} settings\n0 / {gate_counts.pop()}",
                    ha="center",
                    va="center",
                    transform=ax.transAxes,
                    size=8,
                    color="#39454b",
                )
        ax.set_xlim(0.1, 21)
        ax.set_ylim(-0.4, 10.8)
        ax.set_xticks([1, 5, 10, 20], ["1%", "5%", "10%", "20%"])
        ax.yaxis.set_major_locator(FixedLocator([0, 2, 4, 6, 8, 10]))
        ax.grid(axis="y", color="#e0e5e6", lw=0.55, zorder=0)
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#95a0a6")
        ax.tick_params(labelsize=6.6, length=2.4, color="#899298")
    axes[0].set_ylabel("Differences per 1,000\npost-arrival sweep gates", fontsize=7.8)
    axes[1].set_xlabel("Collision-risk threshold", fontsize=8)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=6.25,
        handlelength=2,
        columnspacing=1.25,
    )
    fig.subplots_adjust(left=0.073, right=0.995, top=0.88, bottom=0.30, wspace=0.23)
    fig.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main(source, output):
    if source is None:
        with (
            Path(__file__).with_name("three_way_counts.csv").open(newline="") as stream
        ):
            cells = list(csv.DictReader(stream))
        for row in cells:
            for name in ("tau", "all_prefix_differences", "all_prefix_gates"):
                row[name] = float(row[name]) if name == "tau" else int(row[name])
    else:
        cells = build_rows(read_counts(source))
    output.mkdir(parents=True, exist_ok=True)
    with (output / "three_way_counts.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(cells[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(cells)
    plot(cells, output / "fig7_three_way.pdf")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--source",
        type=Path,
        help="Path to gate_counts.json or calibrated_forest output directory",
    )
    p.add_argument("output", type=Path, help="Output directory for CSV and figure")
    a = p.parse_args()
    main(a.source, a.output)
