"""Threshold-grid incidence and terminal occupancy decomposition on prefix risk streams.

The retrospective streams store corridor labels inline; for the prospective
streams, pass box_labels.json as the optional fourth argument.
"""

import argparse
import gzip
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

TAUS = [0.01, 0.05, 0.10, 0.20]
MODELS = ["fitted", "nominal", "medium", "sharp"]
GRID = np.round(
    np.arange(0.01, 0.2000001, 0.001), 6
)  # threshold-free sweep, uniform on [0.01, 0.20]


def load(path, labels=None):
    rows = [json.loads(line) for line in gzip.open(path, "rt")]
    if labels is not None:
        for r in rows:
            assert r["labels"] is None
            r["labels"] = labels[r["window"]]
    rows = [r for r in rows if r["order"] == "point_time"]
    by_window = defaultdict(list)
    for r in rows:
        by_window[r["window"]].append(r)
    for w in by_window.values():
        w.sort(key=lambda r: r["t"])
    if labels is not None:
        assert set(by_window) == set(labels)
    else:
        assert len(by_window) == 96
    return by_window


def analyse_model(by_window):
    out = {}
    gaps = []
    grid_hits = np.zeros(len(GRID))
    grid_windows = [set() for _ in GRID]
    n_post = 0
    for wid, rows in by_window.items():
        for r in rows[1:]:
            j, p = np.array(r["joint"]), np.array(r["projected"])
            gaps.extend(np.abs(j - p).tolist())
            lo, hi = np.minimum(j, p), np.maximum(j, p)
            # readers disagree at tau iff exactly one risk <= tau, i.e. lo <= tau < hi
            hit = (lo[None, :] <= GRID[:, None]) & (GRID[:, None] < hi[None, :])
            grid_hits += hit.sum(axis=1)
            for g in np.flatnonzero(hit.any(axis=1)):
                grid_windows[g].add(wid)
            n_post += len(j)
    gaps = np.array(gaps)
    out["post_arrival_gates"] = n_post
    out["abs_risk_gap"] = dict(
        max=float(gaps.max()),
        q99=float(np.quantile(gaps, 0.99)),
        q999=float(np.quantile(gaps, 0.999)),
        over_1e_3=int((gaps > 1e-3).sum()),
        over_1e_2=int((gaps > 1e-2).sum()),
        over_5e_2=int((gaps > 5e-2).sum()),
    )
    rate = grid_hits / n_post
    out["threshold_free"] = dict(
        grid="tau uniform on 0.010..0.200 step 0.001",
        mean_gate_rate=float(rate.mean()),
        max_gate_rate=float(rate.max()),
        tau_at_max=float(GRID[int(rate.argmax())]),
        taus_with_any_disagreement=int((grid_hits > 0).sum()),
        grid_points=len(GRID),
        mean_window_rate=float(
            np.mean([len(s) for s in grid_windows]) / len(by_window)
        ),
        windows=len(by_window),
        windows_disagreeing_at_some_tau=len(set().union(*grid_windows)),
        logs_disagreeing_at_some_tau=len(
            {w.split("_")[0] for w in set().union(*grid_windows)}
        ),
    )
    per_tau = {}
    for k, tau in enumerate(TAUS):
        dis = cert_dis = flagged = dis_flagged = 0
        dis_init_agree = 0
        windows, windows_ia, logs, logs_ia = set(), set(), set(), set()
        for wid, rows in by_window.items():
            j0, p0 = np.array(rows[0]["joint"]), np.array(rows[0]["projected"])
            init_agree = (j0 <= tau) == (p0 <= tau)
            for r in rows[1:]:
                j, p = np.array(r["joint"]), np.array(r["projected"])
                d = (j <= tau) != (p <= tau)
                cert = np.array(
                    [(r["pass_masks"][k] >> q) & 1 for q in range(len(j))], bool
                )
                dis += int(d.sum())
                cert_dis += int((d & cert).sum())
                flagged += int((~cert).sum())
                dis_flagged += int((d & ~cert).sum())
                dis_init_agree += int((d & init_agree).sum())
                if d.any():
                    windows.add(wid)
                    logs.add(wid.split("_")[0])
                if (d & init_agree).any():
                    windows_ia.add(wid)
                    logs_ia.add(wid.split("_")[0])
        per_tau[str(tau)] = dict(
            disagreements=dis,
            disagreements_on_initially_agreeing=dis_init_agree,
            certified_but_disagreeing=cert_dis,
            uncertified_gates=flagged,
            disagreements_among_uncertified=dis_flagged,
            windows_with_disagreement=len(windows),
            logs_with_disagreement=len(logs),
            windows_with_disagreement_initially_agreeing=len(windows_ia),
            logs_with_disagreement_initially_agreeing=len(logs_ia),
        )
    out["per_threshold"] = per_tau
    return out


def terminal_decomposition(by_window, geometry, tau=0.10):
    """Classify occupied terminal sweeps released by each reader by candidate support."""
    rows_out = []
    for wid, rows in sorted(by_window.items()):
        d = np.load(Path(geometry) / wid / "model.npz")
        support = d["mode_collision"].any(
            axis=(0, 1)
        )  # some candidate occupied mode intersects sweep
        last = rows[-1]
        for q, occ in enumerate(last["labels"]):
            if not occ:
                continue
            rows_out.append(
                dict(
                    window=wid,
                    sweep=q,
                    in_support=bool(support[q]),
                    joint=last["joint"][q],
                    projected=last["projected"][q],
                )
            )
    summary = {}
    for reader in ("joint", "projected"):
        rel = [r for r in rows_out if r[reader] <= tau]
        summary[reader] = dict(
            occupied=len(rows_out),
            released=len(rel),
            released_outside_support=sum(not r["in_support"] for r in rel),
            released_inside_support=sum(r["in_support"] for r in rel),
            released_inside_support_risk_below_1e_6=sum(
                r["in_support"] and r[reader] < 1e-6 for r in rel
            ),
        )
    summary["occupied_outside_support"] = sum(not r["in_support"] for r in rows_out)
    summary["occupied_inside_support"] = sum(r["in_support"] for r in rows_out)
    inside = [r for r in rows_out if r["in_support"]]
    summary["inside_support_released_joint"] = sum(r["joint"] <= tau for r in inside)
    return summary, rows_out


def disagreement_list(by_window, tau=0.10):
    out = []
    for wid, rows in sorted(by_window.items()):
        j0, p0 = np.array(rows[0]["joint"]), np.array(rows[0]["projected"])
        for r in rows[1:]:
            for q, (j, p) in enumerate(zip(r["joint"], r["projected"])):
                if (j <= tau) != (p <= tau):
                    out.append(
                        dict(
                            window=wid,
                            t=r["t"],
                            sweep=q,
                            joint=j,
                            projected=p,
                            occupied=bool(r["labels"][q]),
                            initially_agreeing=bool((j0[q] <= tau) == (p0[q] <= tau)),
                        )
                    )
    return out


def main(prefix_dir, geometry, dest, label_file=None):
    prefix_dir, dest = Path(prefix_dir), Path(dest)
    labels = None
    if label_file:
        raw_labels = json.loads(Path(label_file).read_text())
        labels = (
            {r["id"]: r["labels"] for r in raw_labels}
            if isinstance(raw_labels, list)
            else raw_labels
        )
    dest.mkdir(parents=True, exist_ok=True)
    result = {}
    streams = {}
    for m in MODELS:
        f = prefix_dir / f"{m}_prefixes.jsonl.gz"
        streams[m] = load(f, labels)
        result[m] = analyse_model(streams[m])
    term, term_rows = terminal_decomposition(streams["fitted"], geometry)
    result["fitted_terminal_tau_0.10"] = term
    dis = disagreement_list(streams["fitted"])
    result["fitted_disagreements_tau_0.10"] = dict(
        count=len(dis),
        joint_release_projected_hold=sum(
            d["joint"] <= 0.1 < d["projected"] for d in dis
        ),
        occupied=sum(d["occupied"] for d in dis),
        max_abs_gap=max((abs(d["joint"] - d["projected"]) for d in dis), default=0.0),
    )
    (dest / "summary.json").write_text(json.dumps(result, indent=1) + "\n")
    (dest / "terminal_occupied.json").write_text(json.dumps(term_rows, indent=1) + "\n")
    (dest / "fitted_disagreements.json").write_text(json.dumps(dis, indent=1) + "\n")
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prefix_dir", type=Path, help="Directory with *_prefixes.jsonl.gz")
    parser.add_argument("geometry", type=Path, help="Geometry directory")
    parser.add_argument("dest", type=Path, help="Output directory")
    parser.add_argument("label_file", nargs="?", type=Path, help="Optional box_labels.json")
    a = parser.parse_args()
    main(a.prefix_dir, a.geometry, a.dest, a.label_file)
