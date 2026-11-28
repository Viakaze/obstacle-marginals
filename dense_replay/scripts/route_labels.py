"""Post hoc planning consequences in the dense windows (target-frame vehicle-box labels).

Gates are exact (rational risks compared with 1/10; risk <= 1/10 releases).  The 20 m route
rule takes the first released corridor among the centre, +3 m and -3 m corridors (indices 4, 5, 3)
and otherwise waits.  Labels state whether each corridor of the window's target frame intersects an
annotated vehicle box; they are read only after all decisions have been computed.
"""

from __future__ import annotations

import argparse
import json
import sys
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import dense_ve as dv  # noqa: E402

TAU = Fraction(1, 10)
ROUTE = (4, 5, 3)


def route(gates):
    return next((k for k in ROUTE if gates[k]), -1)


def decide(job):
    npz, arrivals = map(Path, job)
    w = dv.Window(npz, arrivals)
    if w.n <= 4:
        return None
    out = dict(id=npz.parent.name, n=w.n, laws={})
    for law in ("fitted", "nominal"):
        exact, _ = dv.evaluate_window(w, law, exact=True)
        T = len(w.arr)
        out["laws"][law] = {
            r: [[1 - exact[r][t][q] <= TAU for q in range(w.nq)] for t in range(T + 1)]
            for r in exact
        }
    return out


def summarize(rows, labels, law):
    occupied = sum(sum(labels[r["id"]]) for r in rows)
    res = dict(
        windows=len(rows),
        corridors=9 * len(rows),
        occupied=occupied,
        prefixes=0,
        route_prefixes=0,
        route_windows=0,
        terminal_route_windows=[],
        released_occupied={},
        held_clear={},
        selection={},
        terminal_differences={},
        eligible_differences={},
    )
    for reader in ("joint", "projected"):
        res["released_occupied"][reader] = 0
        res["held_clear"][reader] = 0
        res["selection"][reader] = dict(occupied=0, clear=0, wait=0)
    for r in rows:
        y = labels[r["id"]]
        g = r["laws"][law]
        T = len(g["joint"]) - 1
        res["prefixes"] += T
        diff = [
            t
            for t in range(1, T + 1)
            if route(g["joint"][t]) != route(g["projected"][t])
        ]
        res["route_prefixes"] += len(diff)
        res["route_windows"] += bool(diff)
        rj, rp = route(g["joint"][T]), route(g["projected"][T])
        if rj != rp:
            res["terminal_route_windows"].append(
                dict(
                    id=r["id"],
                    joint=rj,
                    projected=rp,
                    occupied={k: y[k] for k in ROUTE},
                )
            )
        for reader in ("joint", "projected"):
            final = g[reader][T]
            res["released_occupied"][reader] += sum(final[q] and y[q] for q in range(9))
            res["held_clear"][reader] += sum(
                (not final[q]) and not y[q] for q in range(9)
            )
            k = route(final)
            res["selection"][reader][
                "wait" if k == -1 else ("occupied" if y[k] else "clear")
            ] += 1
        storage = {q for q in range(9) if g["joint"][0][q] != g["projected"][0][q]}
        for q in range(9):
            if g["joint"][T][q] != g["projected"][T][q]:
                key = (
                    "projected_release" if g["projected"][T][q] else "joint_release"
                ) + ("_occupied" if y[q] else "_clear")
                res["terminal_differences"][key] = (
                    res["terminal_differences"].get(key, 0) + 1
                )
        for t in range(1, T + 1):
            for q in range(9):
                if q not in storage and g["joint"][t][q] != g["projected"][t][q]:
                    key = (
                        "projected_release" if g["projected"][t][q] else "joint_release"
                    ) + ("_occupied" if y[q] else "_clear")
                    res["eligible_differences"][key] = (
                        res["eligible_differences"].get(key, 0) + 1
                    )
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("geometry", type=Path)
    ap.add_argument("returns", type=Path)
    ap.add_argument("labels", type=Path, help="JSON {window: [9 booleans]}")
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    files = sorted(a.geometry.glob("*/*/input.npz"))
    assert len(files) == 288
    jobs = [
        (
            str(f),
            str(
                a.returns / f.parent.parent.name / f"{f.parent.name}.json"
            ),
        )
        for f in files
    ]
    with Pool(a.workers) as pool:
        rows = [r for r in pool.map(decide, jobs) if r]
    rows.sort(key=lambda r: r["id"])
    labels = json.loads(a.labels.read_text())  # read only after all decisions exist
    assert all(len(labels[r["id"]]) == 9 for r in rows)
    summary = {law: summarize(rows, labels, law) for law in ("fitted", "nominal")}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "route_label_summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
