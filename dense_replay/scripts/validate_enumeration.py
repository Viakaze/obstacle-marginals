"""Compare the elimination readers with reference enumeration on every tractable window.

For each of the 288 dense windows whose compact components stay within 1,296 local
assignments, `compact_worlds` (in the reference enumeration module) enumerates both
readers with exact rationals under the nominal law.  This script requires the exact
elimination result to be identical and the float64 result to agree within 1e-12 for
every sweep, prefix and reader.
"""

import argparse
import json
import sys
from fractions import Fraction
from math import prod
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import dense_ve as dv
import enumeration


def reference_clear(mod, w: dv.Window):
    K = mod.laws()
    classes = [mod.equivalents(x, y) for x, y in zip(w.d_raw, w.h_raw)]
    groups = mod.groups(w.mask) if w.n else []
    maxrows = max([1] + [prod(len(classes[i]) for i in g) for g in groups])
    if maxrows > mod.CAP:
        return None
    obstacle = w.h.any(axis=1) if w.n else np.zeros((0, 9), bool)
    T = len(w.arr)
    prob = [[[Fraction(1)] * 9 for _ in range(2)] for _ in range(T + 1)]
    for g in groups:
        if not obstacle[g].any():
            continue
        tables = mod.compact_worlds(
            g, w.d_raw, w.h_raw, w.b_raw, w.obs_raw, w.arr, classes, K
        )
        for t, (P0, P1) in enumerate(tables):
            for r, vec in enumerate((P0, P1)):
                prob[t][r] = [x * y for x, y in zip(prob[t][r], vec)]
    return prob


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("geometry", type=Path, help="All-candidate geometry directory")
    ap.add_argument("returns", type=Path, help="Matched-returns directory")
    ap.add_argument("out", type=Path, help="Output directory")
    a = ap.parse_args()
    files = sorted(a.geometry.glob("*/*/input.npz"))
    assert len(files) == 288
    rows, worst, compared, values = [], 0.0, 0, 0
    for npz in files:
        cohort, wid = npz.parent.parent.name, npz.parent.name
        w = dv.Window(npz, a.returns / cohort / f"{wid}.json")
        ref = reference_clear(enumeration, w)
        if ref is None:
            continue
        exact, _ = dv.evaluate_window(w, "nominal", exact=True)
        flt, _ = dv.evaluate_window(w, "nominal", exact=False)
        compared += 1
        for t in range(len(w.arr) + 1):
            for r, reader in enumerate(("joint", "projected")):
                for q in range(9):
                    values += 1
                    assert exact[reader][t][q] == ref[t][r][q], (wid, reader, t, q)
                    worst = max(worst, abs(float(ref[t][r][q]) - flt[reader][t][q]))
        rows.append(dict(id=wid, n=w.n))
    assert worst < 1e-12, worst
    result = dict(
        windows_compared=compared,
        values=values,
        exact_identical=True,
        float_max_abs_error=worst,
        candidates=[min(r["n"] for r in rows), max(r["n"] for r in rows)],
    )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "enumeration_validation.json").write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
