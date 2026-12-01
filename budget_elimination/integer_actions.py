"""Exact-integer verification of incident window/configuration pairs under the road grid."""

import argparse
import json
from fractions import Fraction
from functools import reduce
from math import gcd
from pathlib import Path

import numpy as np

from road import kernel, read


def primitive(row):
    return row // reduce(gcd, row)


def integers(row):
    ratios = [float(x).as_integer_ratio() for x in row]
    scale = max(b for _, b in ratios)
    return primitive(np.array([a * (scale // b) for a, b in ratios], dtype=object))


def gates(mass, event):
    total = sum(mass)
    return [10 * sum(mass[col]) <= total for col in event.T]


def crosscheck(cohort, output):
    refs = read(output / "road_events.json")
    keys = sorted({(r["id"], r["e"], r["b"]) for r in refs})
    times = read(cohort / "point_times.json")
    checked = 0
    smallest = Fraction(1)
    for wid, eps, scale in keys:
        clock = times[wid]
        with np.load(cohort / "geometry" / wid / "model.npz") as data:
            hist, obs = data["prefix_bins"], data["prefix_obs"]
            world, event, future = data["world"], data["ev"], data["bins"]
        p = np.prod(np.array([2, 8, 2, 2, 3, 3], dtype=object)[world], axis=1)
        h = kernel(eps, scale, True)
        k = kernel(eps, scale)
        for z, bins in zip(obs, hist.T):
            p *= primitive(integers(h[z])[bins])
        approx = np.ones(len(p), dtype=object)
        for i, col in enumerate(world.T):
            m = primitive(np.array([sum(p[col == a]) for a in range(6)], dtype=object))
            approx *= m[col]
        prev = np.array(gates(p, event)) == np.array(gates(approx, event))
        differences = []
        for t, i in enumerate(clock["order"], 1):
            z, j = clock["bins"][i], clock["slots"][i]
            likelihood = primitive(integers(k[z])[future[:, j]])
            p *= likelihood
            approx *= likelihood
            jr = np.array(gates(p, event))
            ar = np.array(gates(approx, event))
            checked += 9
            for q in np.flatnonzero(prev & (jr != ar)):
                pr = Fraction(sum(p[event[:, q]]), sum(p))
                sr = Fraction(sum(approx[event[:, q]]), sum(approx))
                smallest = min(
                    smallest, abs(pr - Fraction(1, 10)), abs(sr - Fraction(1, 10))
                )
                differences.append((int(t), int(q), bool(ar[q])))
        expected = sorted(
            (r["prefix"], r["q"], r["product"] <= 0.1)
            for r in refs
            if (r["id"], r["e"], r["b"]) == (wid, eps, scale)
        )
        assert sorted(differences) == expected
    report = dict(
        incident_window_arms=len(keys),
        prefix_gate_pairs=checked,
        disagreements=len(refs),
        min_incident_distance_from_gate=float(smallest),
    )
    (output / "integer_crosscheck.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cohort", type=Path, help="Cohort directory")
    ap.add_argument("output", type=Path, help="Output directory")
    args = ap.parse_args()
    crosscheck(args.cohort, args.output)
