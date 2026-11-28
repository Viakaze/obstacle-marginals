"""Signature tables and hull certificates on random small windows.

1. Contracting the joint and projected signature tables with every received prefix reproduces
   brute-force enumeration (float64, 1e-12).
2. For every sweep and threshold, the Proposition 8 cutoffs built from the product of component
   signature tables never certify a gate on which the readers disagree, for the recorded arrivals
   and for 30 further random reading sequences per instance.
"""

from __future__ import annotations

import json
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import dense_ve as dv  # noqa: E402
from test_bruteforce import brute, instance  # noqa: E402

TAUS = (Fraction(1, 100), Fraction(1, 20), Fraction(1, 10), Fraction(1, 5))
MARGIN = 1e-9


def product_points(tabs, q):
    """Flattened products over components of (total, clear) masses for sweep q."""
    tot = np.ones(1)
    clr = np.ones(1)
    for comp, T in tabs:
        r = comp.sweeps.index(q) + 1
        tot = np.multiply.outer(tot, T[0]).reshape(-1)
        clr = np.multiply.outer(clr, T[r]).reshape(-1)
    return tot, clr


def main():
    rng = np.random.default_rng(1126)
    checked = certified = unsound = 0
    with tempfile.TemporaryDirectory() as tmp:
        for case in range(120):
            n = int(rng.integers(1, 6))
            arrays, arr = instance(
                rng, n, int(rng.integers(1, 6)), int(rng.integers(1, 4)), 3
            )
            npz = Path(tmp) / f"{case}.npz"
            np.savez(npz, menu=np.zeros((1, 3)), **arrays)
            ap = Path(tmp) / f"{case}.json"
            law_name = "fitted" if case % 2 else "nominal"
            dv.DIRECT_LIMIT = 1 if case % 3 == 0 else 4096
            sequences = [arr] + [
                dict(
                    indices=arr["indices"],
                    bins=[int(v) for v in rng.integers(0, 121, len(arr["bins"]))],
                )
                for _ in range(30)
            ]
            hist_law, law = dv.LAWS[law_name](True), dv.LAWS[law_name](False)
            for k, seq in enumerate(sequences):
                ap.write_text(json.dumps(seq))
                w = dv.Window(npz, ap)
                if k == 0:
                    comps = [
                        dv.Component(w, o, (hist_law, law), False) for o in w.components
                    ]
                    comps = [c for c in comps if c.sweeps]
                    tabs = {"joint": [], "projected": []}
                    for c in comps:
                        marg = c.marginals()
                        for reader in tabs:
                            T, slots, _ = c.signature_tables(reader, marg)
                            tabs[reader].append((c, T / T.max(), slots))
                    cut = {}
                    structural = w.structural()
                    for q in range(w.nq):
                        rel_j = [(c, T) for c, T, _ in tabs["joint"] if q in c.sweeps]
                        rel_p = [
                            (c, T) for c, T, _ in tabs["projected"] if q in c.sweeps
                        ]
                        if not rel_j:
                            continue
                        pj, cj = product_points(rel_j, q)
                        pp, cp = product_points(rel_p, q)
                        ok = pp > 0
                        x = 1 - cp[ok] / pp[ok]
                        for tau in TAUS:
                            y = ((pj[ok] - cj[ok]) - float(tau) * pj[ok]) / pp[ok]
                            cut[q, tau] = dv.hull_cutoffs(x, y)
                ref = brute(w, law_name)
                for t in range(len(w.arr) + 1):
                    prefix = w.arr[:t]
                    clear = {r: [1.0] * w.nq for r in tabs}
                    for r in tabs:
                        for c, T, slots in tabs[r]:
                            vec = dv.contract_signature(T, slots, prefix, law)
                            for i, q in enumerate(c.sweeps, start=1):
                                clear[r][q] *= vec[i] / vec[0]
                    for q in range(w.nq):
                        for r in tabs:
                            checked += 1
                            assert abs(clear[r][q] - float(ref[r][t][q])) < 1e-12, (
                                case,
                                k,
                                r,
                                t,
                                q,
                            )
                        for tau in TAUS:
                            if (q, tau) not in cut:
                                continue
                            t_r, t_h = cut[q, tau]
                            rp = 1 - ref["projected"][t][q]
                            rj = 1 - ref["joint"][t][q]
                            x = float(rp)
                            cert = (rp <= tau and x < t_r - MARGIN) or (
                                rp > tau and x > t_h + MARGIN
                            )
                            if cert or structural[q]:
                                certified += 1
                                if (rp <= tau) != (rj <= tau):
                                    unsound += 1
                                    print(
                                        "unsound",
                                        case,
                                        k,
                                        t,
                                        q,
                                        tau,
                                        float(rp),
                                        float(rj),
                                        t_r,
                                        t_h,
                                    )
    dv.DIRECT_LIMIT = 4096
    print(
        json.dumps(
            dict(
                instances=120,
                sequences_per_instance=31,
                values=checked,
                certified_gates=certified,
                unsound=unsound,
            )
        )
    )
    assert unsound == 0


if __name__ == "__main__":
    main()
