"""Random small windows: variable elimination equals brute-force world enumeration.

Each instance draws depths, corridor flags, historical readings and arrivals, writes them in
the window .npz format, and compares every clear probability of both readers after every prefix
with direct enumeration over all 6^n mode assignments (no mode merging, no components, no
chains).  DIRECT_LIMIT is lowered in half of the instances to force accumulator chains.
"""

from __future__ import annotations

import itertools
import json
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import dense_ve as dv  # noqa: E402


def brute(w: dv.Window, law_name: str):
    hist_law = dv.exact_rows(dv.LAWS[law_name](True))
    law = dv.exact_rows(dv.LAWS[law_name](False))
    n, T = w.n, len(w.arr)
    worlds = list(itertools.product(range(6), repeat=n))
    prior, depth, event = [], [], []
    for x in worlds:
        p = 1
        dep = w.bg.copy()
        ev = np.zeros(w.nq, bool)
        for i, m in enumerate(x):
            p *= dv.PRIOR[m]
            dep = np.minimum(dep, w.d[i, m])
            ev |= w.h[i, m]
        prior.append(p)
        depth.append(dep)
        event.append(ev)
    hist = []
    for p, dep in zip(prior, depth):
        val = p
        for j in range(w.pre):
            val *= int(hist_law[w.obs[j], dep[j]])
        hist.append(val)
    marg = []
    for i in range(n):
        marg.append(
            [sum(hv for hv, x in zip(hist, worlds) if x[i] == m) for m in range(6)]
        )
    proj = []
    for x in worlds:
        val = 1
        for i, m in enumerate(x):
            val *= marg[i][m]
        proj.append(val)
    out = {"joint": [], "projected": []}
    for t in range(T + 1):
        for name, base in (("joint", hist), ("projected", proj)):
            mass = []
            for b, dep in zip(base, depth):
                val = b
                for j, z in w.arr[:t]:
                    val *= int(law[z, dep[w.pre + j]])
                mass.append(val)
            total = sum(mass)
            out[name].append(
                [
                    Fraction(sum(m for m, ev in zip(mass, event) if not ev[q]), total)
                    for q in range(w.nq)
                ]
            )
    return out


def instance(rng, n, pre, slots, nq):
    nb = pre + slots
    bg = rng.integers(40, 121, nb).astype(np.uint8)
    d = np.full((n, 6, nb), 120, np.uint8)
    for i in range(n):
        beams = rng.choice(nb, size=rng.integers(1, min(nb, 5) + 1), replace=False)
        for j in beams:
            base = int(rng.integers(5, int(bg[j])))
            for m in range(1, 6):
                d[i, m, j] = np.uint8(
                    max(1, base + int(rng.integers(-3, 4)))
                    if rng.random() < 0.85
                    else 120
                )
    h = np.zeros((n, 6, nq), bool)
    for i in range(n):
        for q in rng.choice(nq, size=rng.integers(0, nq + 1), replace=False):
            h[i, 1:, q] = rng.random(5) < 0.7
    obs = rng.integers(0, 121, pre).astype(np.uint8)
    arr = dict(
        indices=list(range(slots)), bins=[int(v) for v in rng.integers(0, 121, slots)]
    )
    return dict(d=d, h=h, b=bg, obs=obs), arr


CASES, MAXN = 160, 6


def main():
    rng = np.random.default_rng(20261126)
    failures = 0
    checked = 0
    with tempfile.TemporaryDirectory() as tmp:
        for case in range(CASES):
            n = int(rng.integers(1, MAXN + 1))
            pre, slots, nq = int(rng.integers(1, 7)), int(rng.integers(1, 4)), 3
            arrays, arr = instance(rng, n, pre, slots, nq)
            npz = Path(tmp) / f"{case}.npz"
            np.savez(npz, menu=np.zeros((slots, 3)), **arrays)
            ap = Path(tmp) / f"{case}.json"
            ap.write_text(json.dumps(arr))
            w = dv.Window(npz, ap)
            law_name = "fitted" if case % 2 else "nominal"
            dv.DIRECT_LIMIT = 1 if case % 4 >= 2 else 4096
            ref = brute(w, law_name)
            exact, _ = dv.evaluate_window(w, law_name, exact=True)
            flt, _ = dv.evaluate_window(w, law_name, exact=False)
            for reader in ("joint", "projected"):
                for t in range(len(w.arr) + 1):
                    for q in range(w.nq):
                        checked += 1
                        if exact[reader][t][q] != ref[reader][t][q]:
                            failures += 1
                            print(
                                "exact mismatch",
                                case,
                                reader,
                                t,
                                q,
                                exact[reader][t][q],
                                ref[reader][t][q],
                            )
                        if abs(float(ref[reader][t][q]) - flt[reader][t][q]) > 1e-12:
                            failures += 1
                            print(
                                "float mismatch",
                                case,
                                reader,
                                t,
                                q,
                                float(ref[reader][t][q]),
                                flt[reader][t][q],
                            )
    dv.DIRECT_LIMIT = 4096
    print(
        json.dumps(
            dict(instances=CASES, max_objects=MAXN, values=checked, failures=failures)
        )
    )
    assert failures == 0


if __name__ == "__main__":
    main()
