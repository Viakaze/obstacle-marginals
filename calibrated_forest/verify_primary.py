"""Certify the primary 10% fitted-law outcomes under exact dyadic likelihood semantics.

The cutoff proposed by the numerical hull in each direction becomes a theorem only
after an independently evaluated supporting-line inequality for every signature.
"""

import argparse
from collections import defaultdict
from fractions import Fraction
from functools import reduce
import gzip
import json
from math import gcd, isinf
from pathlib import Path

import numpy as np

from evaluate import CONFIG, GUARD, TAUS, history_state, score_cutoffs, write
from kitti_sensor import kernel


def integers(values):
    pairs = [float(x).as_integer_ratio() for x in values]
    scale = max(b for _, b in pairs)
    vals = np.array([a * (scale // b) for a, b in pairs], dtype=object)
    return vals // reduce(gcd, vals)


def supporting_line(qhit, qmass, signed, cutoff, orientation):
    # x'=x, y'=y on the release side; x'=-x, y'=-y on the hold side.
    # The unnormalized signed group mass can be scaled by any positive constant.
    if isinf(cutoff):
        assert cutoff > 0 and all(orientation * sign < 0 for sign in signed)
        return
    cn, cd = float(cutoff).as_integer_ratio()
    lower_n, lower_d = 0, 1
    upper = None
    for outcome, total, score in zip(qhit, qmass, signed):
        N = orientation * outcome * cd - cn * total
        S = orientation * score
        if S == 0:
            assert N >= 0
        elif S < 0:
            if -N * lower_d > lower_n * (-S):
                lower_n, lower_d = -N, -S
        elif upper is None or N * upper[1] < upper[0] * S:
            upper = N, S
    assert upper is None or lower_n * upper[1] <= upper[0] * lower_d


def exact_checkpoint(data, law):
    world = data["world"]
    mass = np.prod(np.array([2, 8, 2, 2, 3, 3], dtype=object)[world], axis=1)
    for z, depth in zip(data["prefix_obs"], data["prefix_bins"].T):
        row = law[z][depth]
        mass *= row // reduce(gcd, row)
    product = np.ones(len(mass), dtype=object)
    for axis in world.T:
        marginal = np.array([sum(mass[axis == i]) for i in range(6)], dtype=object)
        product *= (marginal // reduce(gcd, marginal))[axis]
    return mass, product


def audit(cohort, prefixes, out):
    with gzip.open(prefixes / "fitted_prefixes.jsonl.gz", "rt") as f:
        rows = defaultdict(list)
        for line in f:
            r = json.loads(line)
            rows[(r["window"], r["order"])].append(r)
    law = kernel(1.0, 0.20)
    dyadic = [integers(row) for row in law]
    counts = defaultdict(int)
    for wid in sorted({w for w, _ in rows}):
        with np.load(cohort / "geometry" / wid / "model.npz") as bundle:
            data = dict(bundle)
        exact, approx = exact_checkpoint(data, dyadic)
        p, r = history_state(data, law)
        events, bins = data["ev"], data["bins"]
        _, ix = np.unique(bins, axis=0, return_inverse=True)
        ix = ix.reshape(-1)
        groups = np.argsort(ix, kind="stable")
        starts = np.r_[0, np.where(np.diff(ix[groups]))[0] + 1]

        def aggregate(vals):
            return np.add.reduceat(vals[groups], starts)

        structural = np.array(rows[(wid, "point_time")][0]["structural"])
        lo, hi = score_cutoffs(ix, p, r, events, structural)
        u = CONFIG["thresholds"].index(0.10)
        lo, hi = lo[u] - GUARD / 2, hi[u] + GUARD / 2
        qmass = aggregate(approx)
        jp = aggregate(exact)
        for q in np.flatnonzero(~structural):
            signed = 10 * aggregate(exact * events[:, q]) - jp
            numerator = aggregate(approx * events[:, q])
            supporting_line(numerator, qmass, signed, lo[q], 1)
            supporting_line(numerator, qmass, signed, -hi[q], -1)
            counts["verified_supporting_lines"] += 2
        for order in ("point_time", "declared_slot"):
            a, b = exact.copy(), approx.copy()
            for row in rows[(wid, order)]:
                if row["t"]:
                    k = dyadic[row["z"]][bins[:, row["slot"]]]
                    likelihood = k // reduce(gcd, k)
                    a *= likelihood
                    b *= likelihood
                joints = [sum(a[mask]) for mask in events.T]
                at = sum(a)
                products = [sum(b[mask]) for mask in events.T]
                bt = sum(b)
                for u, tau in enumerate(TAUS):
                    n, d = Fraction(str(tau)).as_integer_ratio()
                    for q in range(9):
                        assert (d * joints[q] <= n * at) == (row["joint"][q] <= tau)
                        assert (d * products[q] <= n * bt) == (row["projected"][q] <= tau)
                if not row["t"]:
                    continue
                for q in range(9):
                    counts[order + "_exact_action_pairs"] += 4
                    if (row["pass_masks"][2] >> q) & 1:
                        jr, pr = 10 * joints[q] <= at, 10 * products[q] <= bt
                        assert jr == pr
                        if not structural[q]:
                            cut = lo[q] if pr else hi[q]
                            if np.isfinite(cut):
                                n, d = float(cut).as_integer_ratio()
                                assert d * products[q] < n * bt if pr else d * products[q] > n * bt
                        counts[order + "_certified"] += 1
                        counts[order + "_certified_releases"] += int(pr)
    out.mkdir(parents=True, exist_ok=True)
    write(out / "integer_audit.json", dict(counts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cohort", type=Path, help="Cohort directory with geometry/")
    parser.add_argument("prefixes", type=Path, help="Directory with fitted_prefixes.jsonl.gz")
    parser.add_argument("out", type=Path, help="Output directory")
    args = parser.parse_args()
    audit(args.cohort, args.prefixes, args.out)
