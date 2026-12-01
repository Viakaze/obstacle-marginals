"""Exact reachable-signature support of an eager exact packet, for every window.

Priors and historical likelihoods are positive, so a future depth signature is reachable exactly
when some mode assignment produces it.  For every independent component that meets a sweep, the
set of reachable depth vectors over its declared future slots is built by starting from the
background depths and taking, object by object, the slot-wise minimum with every mode's depths and
removing duplicates.  The packet entry count of a window is sum_c (1 + sweeps of c) * |support_c|.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import dense_ve as dv


def component_support(w: dv.Window, objs, slots):
    vec = np.array([[int(w.bg[j]) for j in slots]], dtype=np.int16)
    for i in objs:
        if not any(w.mask[i, j] for j in slots):
            continue
        modes = np.array(
            [
                [min(int(w.bg[j]), int(w.d[i, rep, j])) for j in slots]
                for rep, _ in w.classes[i]
            ],
            dtype=np.int16,
        )
        vec = np.unique(
            np.minimum(vec[:, None, :], modes[None, :, :]).reshape(-1, len(slots)),
            axis=0,
        )
    return len(vec)


def window_entries(w: dv.Window):
    total = 0
    for objs in w.components:
        sweeps = [
            q
            for q in range(w.nq)
            if any(w.h[i, rep, q] for i in objs for rep, _ in w.classes[i])
        ]
        if not sweeps:
            continue
        slots = [j for j in range(w.pre, w.nb) if any(w.mask[i, j] for i in objs)]
        total += (1 + len(sweeps)) * component_support(w, objs, slots)
    return total


def stats(values):
    v = sorted(values)
    return dict(
        windows=len(v),
        median=statistics.median(v),
        p95=v[min(len(v) - 1, int(0.95 * len(v)))],
        max=v[-1],
        over_1e4=sum(x > 1e4 for x in v),
        over_1e5=sum(x > 1e5 for x in v),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("geometry", type=Path, help="All-candidate geometry directory")
    ap.add_argument("returns", type=Path, help="Matched-returns directory")
    ap.add_argument("out", type=Path, help="Output directory")
    a = ap.parse_args()
    files = sorted(a.geometry.glob("*/*/input.npz"))
    assert len(files) == 288
    rows = []
    for npz in files:
        w = dv.Window(
            npz,
            a.returns / npz.parent.parent.name / f"{npz.parent.name}.json",
        )
        rows.append(dict(id=npz.parent.name, n=w.n, entries=window_entries(w)))
    summary = {
        name: stats([r["entries"] for r in rows if lo <= r["n"] <= hi])
        for name, lo, hi in [
            ("5-10", 5, 10),
            ("11-20", 11, 20),
            ("21-39", 21, 39),
            ("over_four", 5, 39),
        ]
    }
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "support_windows.json").write_text(
        json.dumps(rows, indent=1, sort_keys=True) + "\n"
    )
    (a.out / "support_summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
