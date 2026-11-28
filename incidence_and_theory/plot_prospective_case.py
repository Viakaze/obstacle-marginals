#!/usr/bin/env python3
"""Draw Figure 6, the prospective-cohort case study, from the extracted prospective data.

All plotted values are read from the window's scene model and the exact prefix risks.
"""

from __future__ import annotations

import argparse
import gzip
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import numpy as np


WINDOW_ID = "53f5011b-2a8f-3a73-9d86-805462bb542d_078_04"
SWEEP_IDX = 4
TAU = 0.10


def build_fitted_kernel() -> np.ndarray:
    z = np.arange(121)
    k_mat = np.zeros((121, 121), dtype=np.float64)
    for c in range(121):
        w = np.exp(-0.5 * np.abs(z - c) / 0.50)
        k_mat[:, c] = 0.80 * (w / w.sum()) + 0.20 / 121.0
    return k_mat


def _fmt_sci(val: float) -> str:
    exp = int(np.floor(np.log10(abs(val))))
    mant = val / (10.0**exp)
    return rf"{mant:.1f}\times 10^{{{exp}}}"


def extract_case_data(prospective_data: pathlib.Path) -> dict:
    data = np.load(prospective_data / "geometry" / WINDOW_ID / "model.npz", allow_pickle=False)
    world = data["world"]
    ev = data["ev"]
    bins = data["bins"]
    bg = data["bg"]
    mode_bins = data["mode_bins"]
    prefix_bins = data["prefix_bins"]
    prefix_obs = data["prefix_obs"]
    box_labels = json.loads((prospective_data / "box_labels.json").read_text())
    box_clear = not bool(box_labels[WINDOW_ID][SWEEP_IDX])

    raw = gzip.decompress(
        (prospective_data / "prefixes" / "fitted_prefixes.jsonl.gz").read_bytes()
    ).decode("utf-8")
    wrows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    wrows = sorted(
        [r for r in wrows if r["window"] == WINDOW_ID and r["order"] == "point_time"],
        key=lambda x: x["t"],
    )

    k_mat = build_fitted_kernel()
    prior_m = np.array([2, 8, 2, 2, 3, 3], dtype=np.float64) / 20.0
    p0 = np.prod(prior_m[world], axis=1)
    log_lik = np.zeros(len(world), dtype=np.float64)
    for r_i in range(prefix_bins.shape[1]):
        log_lik += np.log(k_mat[prefix_obs[r_i], prefix_bins[:, r_i]])
    log_w = np.log(p0) + log_lik
    log_w -= log_w.max()
    p_j = np.exp(log_w)
    p_j /= p_j.sum()

    p_p = np.ones(len(world), dtype=np.float64)
    for obj in range(4):
        m = np.array([p_j[world[:, obj] == k].sum() for k in range(6)])
        p_p *= m[world[:, obj]]

    m00 = (world[:, 0] == 0) & (world[:, 1] == 0)
    pj00 = float(p_j[m00].sum())
    pp00 = float(p_p[m00].sum())

    sigs: dict[tuple[int, ...], list[float]] = {}
    for idx in range(len(world)):
        s = tuple(int(x) for x in bins[idx])
        if s not in sigs:
            sigs[s] = [0.0, 0.0, 0.0, 0.0]
        sigs[s][0] += p_j[idx]
        sigs[s][2] += p_p[idx]
        if ev[idx, SWEEP_IDX]:
            sigs[s][1] += p_j[idx]
            sigs[s][3] += p_p[idx]
    pts = [
        (bp / wp, (bj - TAU * wj) / wp) for (wj, bj, wp, bp) in sigs.values() if wp > 0
    ]
    neg = [(x, y) for x, y in pts if y < 0]
    pos = [(x, y) for x, y in pts if y > 0]
    cands_r = [x for x, y in pts if y >= 0]
    cands_h = [x for x, y in pts if y <= 0]
    for x1, y1 in neg:
        for x2, y2 in pos:
            lam = (-y1) / (y2 - y1)
            xi = x1 + lam * (x2 - x1)
            cands_r.append(xi)
            cands_h.append(xi)
    t_r = min(cands_r)
    t_h = max(cands_h)

    shared_obs_near = []
    n_shared_rays = 0
    d0_all, d1_all = [], []
    for r_i in range(prefix_bins.shape[1]):
        bg_h = int(prefix_bins[0, r_i])
        obs_h = int(prefix_obs[r_i])
        d0 = [
            int(x)
            for x in prefix_bins[
                (world[:, 1] == 0) & (world[:, 2] == 0) & (world[:, 3] == 0), r_i
            ]
            if x < bg_h
        ]
        d1 = [
            int(x)
            for x in prefix_bins[
                (world[:, 0] == 0) & (world[:, 2] == 0) & (world[:, 3] == 0), r_i
            ]
            if x < bg_h
        ]
        if d0 and d1:
            n_shared_rays += 1
            d0_all.extend(d0)
            d1_all.extend(d1)
            if obs_h <= 32:
                shared_obs_near.append(obs_h * 0.5)

    ts = [r["t"] for r in wrows]
    slots = [r.get("slot") for r in wrows]
    zs = [r.get("z") for r in wrows]
    joint = [r["joint"][SWEEP_IDX] for r in wrows]
    proj = [r["projected"][SWEEP_IDX] for r in wrows]
    cert = [bool((r["pass_masks"][2] >> SWEEP_IDX) & 1) for r in wrows]

    t_arr = next(t for t, sl in zip(ts, slots) if sl == 3)
    t_trig = next(
        t for t, j, p in zip(ts, joint, proj) if t > 0 and (j <= TAU) != (p <= TAU)
    )

    assert n_shared_rays == 14
    assert t_arr == 4 and t_trig == 7
    assert abs(joint[t_trig] - 0.75289417) < 1e-5
    assert abs(proj[t_trig] - 0.09937638) < 1e-5
    assert abs(t_r - 4.36e-6) < 1e-7
    assert abs(t_h - 0.142553) < 1e-4
    assert cert[:t_trig] == [True] * t_trig and cert[t_trig:] == [False] * (
        len(cert) - t_trig
    )
    assert box_clear is True

    return {
        "ts": ts,
        "slots": slots,
        "zs": zs,
        "joint": joint,
        "proj": proj,
        "cert": cert,
        "t_arr": t_arr,
        "t_trig": t_trig,
        "n_shared_rays": n_shared_rays,
        "t_r": t_r,
        "t_h": t_h,
        "pj00": pj00,
        "pp00": pp00,
        "d0_range_m": (min(d0_all) * 0.5, max(d0_all) * 0.5),
        "d1_range_m": (min(d1_all) * 0.5, max(d1_all) * 0.5),
        "shared_obs_near_m": sorted(shared_obs_near),
        "slot3_o1_m5_m": int(mode_bins[1, 4, 3]) * 0.5,
        "slot3_o0_m4_m": int(mode_bins[0, 3, 3]) * 0.5,
        "slot3_bg_m": int(bg[3]) * 0.5,
        "slot3_obs_m": zs[t_arr] * 0.5,
        "slot4_o1_m5_m": int(mode_bins[1, 4, 4]) * 0.5,
        "slot4_o0_m3_m": int(mode_bins[0, 2, 4]) * 0.5,
        "slot4_bg_m": int(bg[4]) * 0.5,
        "slot4_obs_m": zs[t_trig] * 0.5,
        "box_clear": box_clear,
    }


def make_figure(info: dict, out_paths: list[pathlib.Path]) -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
            "mathtext.fontset": "dejavusans",
            "font.size": 7.5,
            "axes.titlesize": 8.1,
            "axes.labelsize": 7.5,
            "xtick.labelsize": 6.9,
            "ytick.labelsize": 6.9,
            "legend.fontsize": 6.7,
            "axes.linewidth": 0.65,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(6.85, 2.82),
        gridspec_kw={"width_ratios": [1.06, 1.24], "wspace": 0.28},
    )

    c_joint = "#1b4f72"
    c_proj = "#c0392b"
    c_o0 = "#d97706"
    c_o1 = "#2e7d32"
    c_obs = "#111827"
    c_bg = "#6b7280"

    t_arr = info["t_arr"]
    t_trig = info["t_trig"]
    slot_arr = info["slots"][t_arr]
    slot_trig = info["slots"][t_trig]

    # Panel (a): Occlusion coupling in the finite model vs. measured returns
    ax1.set_title(
        "(a) Coupled occlusion and triggering returns", fontweight="bold", pad=6
    )
    ax1.set_xlim(12.2, 23.2)
    ax1.set_ylim(-0.68, 2.75)
    ax1.set_xlabel("Range along beam (m)")
    ax1.set_yticks([0.0, 1.05, 2.12])
    ax1.set_yticklabels(
        [
            f"Trigger $t={t_trig}$\n(slot {slot_trig})",
            f"Arrival $t={t_arr}$\n(slot {slot_arr})",
            f"History\n({info['n_shared_rays']} rays)",
        ]
    )
    ax1.tick_params(axis="y", length=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", linestyle=":", linewidth=0.5, alpha=0.55, color="#9ca3af")

    y_h = 2.12
    ax1.hlines(y_h, 12.5, 22.6, color="#d1d5db", linewidth=1.1, zorder=1)
    d0_lo, d0_hi = info["d0_range_m"]
    d1_lo, d1_hi = info["d1_range_m"]
    ax1.add_patch(
        mpatches.FancyBboxPatch(
            (d0_lo - 0.12, y_h + 0.09),
            (d0_hi - d0_lo) + 0.24,
            0.22,
            boxstyle="round,pad=0.02",
            facecolor="#fef3c7",
            edgecolor=c_o0,
            linewidth=0.9,
            zorder=2,
        )
    )
    ax1.text(
        (d0_lo + d0_hi) / 2,
        y_h + 0.20,
        r"$O_0$",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#92400e",
        fontweight="bold",
        zorder=4,
    )
    ax1.add_patch(
        mpatches.FancyBboxPatch(
            (d1_lo - 0.12, y_h - 0.31),
            (d1_hi - d1_lo) + 0.24,
            0.22,
            boxstyle="round,pad=0.02",
            facecolor="#dcfce7",
            edgecolor=c_o1,
            linewidth=0.9,
            zorder=2,
        )
    )
    ax1.text(
        (d1_lo + d1_hi) / 2,
        y_h - 0.20,
        r"$O_1$",
        ha="center",
        va="center",
        fontsize=6.5,
        color="#166534",
        fontweight="bold",
        zorder=4,
    )
    near_pts = sorted(set(info["shared_obs_near_m"]))
    ax1.scatter(
        near_pts, [y_h] * len(near_pts), marker="D", s=18, color=c_obs, zorder=5
    )
    ratio = info["pp00"] / info["pj00"]
    ax1.text(
        16.25,
        y_h + 0.01,
        (
            "Model checkpoint ($t=0$):\n"
            + rf"Joint $P(0,0)={_fmt_sci(info['pj00'])}$"
            + "\n"
            + rf"Proj. $\tilde{{P}}(0,0)={_fmt_sci(info['pp00'])}$"
            + rf" ({ratio:.0f}$\times$)"
        ),
        ha="left",
        va="center",
        fontsize=6.15,
        bbox=dict(
            boxstyle="round,pad=0.28",
            facecolor="#f8fafc",
            edgecolor="#94a3b8",
            linewidth=0.65,
        ),
        zorder=4,
    )

    y_4 = 1.05
    ax1.hlines(y_4, 12.5, info["slot3_bg_m"], color="#9ca3af", linewidth=1.2, zorder=1)
    ax1.plot(
        [info["slot3_bg_m"], info["slot3_bg_m"]],
        [y_4 - 0.16, y_4 + 0.16],
        color=c_bg,
        linewidth=1.6,
        zorder=2,
    )
    ax1.scatter([info["slot3_o0_m4_m"]], [y_4], marker="o", s=25, color=c_o0, zorder=4)
    ax1.scatter([info["slot3_o1_m5_m"]], [y_4], marker="s", s=27, color=c_o1, zorder=4)
    ax1.scatter([info["slot3_obs_m"]], [y_4], marker="D", s=27, color=c_obs, zorder=5)
    ax1.text(
        info["slot3_o0_m4_m"],
        y_4 + 0.21,
        r"$O_0$(m4)",
        ha="center",
        va="bottom",
        fontsize=6.05,
        color="#92400e",
    )
    ax1.text(
        info["slot3_o1_m5_m"] + 0.15,
        y_4 + 0.21,
        r"$O_1$(m5)",
        ha="center",
        va="bottom",
        fontsize=6.05,
        color="#166534",
    )
    slot3_obs_label = (
        f"obs = bg ({info['slot3_obs_m']:.1f} m)"
        if np.isclose(info["slot3_obs_m"], info["slot3_bg_m"])
        else f"obs {info['slot3_obs_m']:.1f} m"
    )
    ax1.text(
        info["slot3_obs_m"] + 0.15,
        y_4 + 0.21,
        slot3_obs_label,
        ha="right",
        va="bottom",
        fontsize=6.05,
        color=c_obs,
        fontweight="bold",
    )
    ax1.text(
        17.6,
        y_4 - 0.24,
        r"Downweights $O_1$(m5) $\rightarrow$ amplifies $\tilde{P}(0,0)$",
        ha="center",
        va="top",
        fontsize=6.0,
        color="#374151",
    )

    y_7 = 0.00
    ax1.hlines(y_7, 12.5, info["slot4_obs_m"], color="#9ca3af", linewidth=1.2, zorder=1)
    ax1.plot(
        [info["slot4_bg_m"], info["slot4_bg_m"]],
        [y_7 - 0.16, y_7 + 0.16],
        color=c_bg,
        linewidth=1.6,
        zorder=2,
    )
    ax1.scatter([info["slot4_o0_m3_m"]], [y_7], marker="o", s=25, color=c_o0, zorder=4)
    ax1.scatter([info["slot4_o1_m5_m"]], [y_7], marker="s", s=27, color=c_o1, zorder=4)
    ax1.scatter([info["slot4_obs_m"]], [y_7], marker="D", s=27, color=c_obs, zorder=5)
    ax1.text(
        info["slot4_o0_m3_m"] - 0.15,
        y_7 + 0.21,
        r"$O_0$(m3)",
        ha="right",
        va="bottom",
        fontsize=6.05,
        color="#92400e",
    )
    ax1.text(
        info["slot4_o1_m5_m"] + 0.10,
        y_7 + 0.21,
        r"$O_1$(m5)",
        ha="left",
        va="bottom",
        fontsize=6.05,
        color="#166534",
    )
    ax1.text(
        info["slot4_bg_m"] - 0.20,
        y_7 + 0.21,
        f"bg {info['slot4_bg_m']:.1f}",
        ha="right",
        va="bottom",
        fontsize=5.85,
        color=c_bg,
    )
    ax1.text(
        info["slot4_obs_m"] + 0.15,
        y_7 + 0.21,
        f"obs {info['slot4_obs_m']:.1f} m",
        ha="center",
        va="bottom",
        fontsize=6.05,
        color=c_obs,
        fontweight="bold",
    )
    ax1.text(
        17.6,
        y_7 - 0.24,
        r"2nd near-bg return $\rightarrow$ projected crosses $\tau$",
        ha="center",
        va="top",
        fontsize=6.0,
        color=c_proj,
    )

    leg_a = [
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=c_obs,
            markersize=4.1,
            label="Measured return",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            color="none",
            markerfacecolor=c_o1,
            markersize=4.3,
            label="Model mode depth",
        ),
        Line2D(
            [0],
            [0],
            marker="|",
            color=c_bg,
            linestyle="none",
            markersize=6.2,
            markeredgewidth=1.4,
            label="Model bg",
        ),
    ]
    ax1.legend(
        handles=leg_a,
        loc="lower center",
        bbox_to_anchor=(0.49, -0.40),
        ncol=3,
        frameon=False,
        handletextpad=0.2,
        columnspacing=0.65,
        borderaxespad=0.0,
    )

    # Panel (b): Offline Sweep 4 risk trajectory and per-corridor hull certificate
    ax2.set_title(
        "(b) Sweep 4 offline risk and hull certificate", fontweight="bold", pad=6
    )
    ts = info["ts"]
    joint = info["joint"]
    proj = info["proj"]
    t_h = info["t_h"]

    ax2.axhspan(t_h, 1.06, facecolor="#edf7f0", alpha=0.85, zorder=0)
    ax2.axhspan(0.0, t_h, facecolor="#fef3c7", alpha=0.78, zorder=0)
    ax2.axhline(t_h, color="#b45309", linestyle=":", linewidth=0.95, zorder=1)
    ax2.axhline(TAU, color="#374151", linestyle="--", linewidth=0.95, zorder=2)

    ax2.axvline(t_arr, color="#9ca3af", linestyle=":", linewidth=0.7, zorder=1)
    ax2.axvline(t_trig, color=c_proj, linestyle=":", linewidth=0.85, alpha=0.72, zorder=1)

    ax2.plot(
        ts,
        joint,
        color=c_joint,
        linestyle="-",
        linewidth=1.55,
        marker="o",
        markersize=4.1,
        label="Joint reader (model)",
        zorder=4,
    )
    ax2.plot(
        ts,
        proj,
        color=c_proj,
        linestyle="--",
        linewidth=1.45,
        marker="s",
        markersize=3.9,
        label="Once-projected reader",
        zorder=4,
    )

    uncert_ts = [t for t, ok in zip(ts, info["cert"]) if not ok]
    ax2.scatter(
        uncert_ts,
        [proj[t] for t in uncert_ts],
        s=62,
        facecolors="none",
        edgecolors=c_proj,
        linewidths=1.15,
        zorder=5,
    )

    ax2.text(
        0.16,
        0.176,
        rf"Certified hold ($\tilde{{R}} > t_H = {t_h:.3f}$)",
        fontsize=6.0,
        color="#166534",
        va="bottom",
    )
    ax2.text(
        0.16,
        0.014,
        r"Unresolved $[t_R, t_H]$ (release needs $\tilde{R} < t_R$)",
        fontsize=5.85,
        color="#92400e",
        va="bottom",
    )
    ax2.text(
        5.32,
        0.086,
        rf"$\tau = {TAU:.2f}$",
        fontsize=5.75,
        color="#1f2937",
        va="top",
        ha="left",
        fontweight="bold",
    )

    ax2.annotate(
        f"$t={t_arr}$: {joint[t_arr]:.3f} vs. {proj[t_arr]:.3f}\n(certified hold)",
        xy=(t_arr - 0.06, proj[t_arr] + 0.01),
        xytext=(1.70, 0.77),
        ha="center",
        va="center",
        fontsize=6.05,
        color="#374151",
        arrowprops=dict(
            arrowstyle="->", color="#6b7280", lw=0.75, shrinkA=3, shrinkB=4
        ),
        zorder=5,
    )

    ax2.annotate(
        "",
        xy=(float(t_trig), proj[t_trig] + 0.03),
        xytext=(float(t_trig), joint[t_trig] - 0.03),
        arrowprops=dict(arrowstyle="<->", color="#7f1d1d", lw=0.95),
        zorder=5,
    )
    delta_trig = joint[t_trig] - proj[t_trig]
    ax2.annotate(
        rf"$\Delta = {delta_trig:.3f}$"
        + f"\n{joint[t_trig]:.3f} vs. {proj[t_trig]:.3f}\n"
        + r"release fails $t_R$",
        xy=(t_trig - 0.04, 0.42),
        xytext=(5.08, 0.39),
        ha="center",
        va="center",
        fontsize=5.95,
        color="#7f1d1d",
        bbox=dict(
            boxstyle="round,pad=0.24",
            facecolor="#fff7ed",
            edgecolor="#c0392b",
            linewidth=0.65,
        ),
        arrowprops=dict(
            arrowstyle="->", color="#991b1b", lw=0.75, shrinkA=2, shrinkB=3
        ),
        zorder=6,
    )

    label_line = (
        "No vehicle box in corridor" if info["box_clear"] else "Vehicle box in corridor"
    )
    ax2.text(
        0.14,
        0.47,
        f"Measured label ($t={ts[-1]}$):\n{label_line}\n(handoff gap $\\neq$ collision)",
        ha="left",
        va="center",
        fontsize=5.85,
        color="#1e293b",
        bbox=dict(
            boxstyle="round,pad=0.24",
            facecolor="#ffffff",
            edgecolor="#64748b",
            linewidth=0.65,
        ),
        zorder=6,
    )

    xlabels = ["0\n(save)"] + [
        f"{t}\n(s{sl})" for t, sl in zip(ts[1:], info["slots"][1:])
    ]
    ax2.set_xticks(ts)
    ax2.set_xticklabels(xlabels, fontsize=6.35)
    ax2.set_xlim(-0.25, 8.35)
    ax2.set_ylim(-0.02, 1.06)
    ax2.set_xlabel("Point-time arrival step (menu slot)")
    ax2.set_ylabel("Corridor risk")
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.50, -0.44),
        ncol=2,
        frameon=False,
        handletextpad=0.35,
        columnspacing=1.0,
        borderaxespad=0.0,
    )

    fig.subplots_adjust(left=0.105, right=0.985, top=0.90, bottom=0.295)
    for out_path in out_paths:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=300, metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "prospective_data",
        type=pathlib.Path,
        help="Extracted prospective data directory",
    )
    parser.add_argument("out", type=pathlib.Path, nargs="+", help="Output PDF path(s)")
    args = parser.parse_args()
    info = extract_case_data(args.prospective_data)
    make_figure(info, args.out)
    print(f"Figure 6 rendered to {[str(p) for p in args.out]}")


if __name__ == "__main__":
    main()
