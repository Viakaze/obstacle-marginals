"""Finite-domain quantization, interval-budget and reflection-symmetry checks."""

import argparse
from collections import defaultdict
from decimal import Decimal as D, localcontext
from fractions import Fraction as F
from itertools import product, combinations
from pathlib import Path
import json
import math
import random
import numpy as np
from nominal import INCIDENT, law, save
from reachable import integers, score_contract, left_cut


def brute_quantization(folder, generated):
    f = folder / ("candidate__" + INCIDENT + ".npz")
    with np.load(f) as m:
        bins = m["bins"][:, :2].tolist()
        events = m["ev"][:, 1].tolist()
        worlds = m["world"].tolist()
        mass, _ = integers(m["posterior"])
    marg = [
        [sum(wt for state, wt in zip(worlds, mass) if state[o] == x) for x in range(6)]
        for o in range(len(worlds[0]))
    ]
    cells = defaultdict(lambda: [0, 0, 0, 0])
    for world, weight, s, hit in zip(worlds, mass, bins, events):
        v = math.prod(row[k] for row, k in zip(marg, world))
        t = cells[tuple(s)]
        for j, term in enumerate([weight, v, weight * hit, v * hit]):
            t[j] += term
    kernel, _ = law(folder / "kernel_f64le.bin")
    rows = []
    specific = None
    for first, second in product(range(121), repeat=2):
        vals = [0] * 4
        for (i, j), cs in cells.items():
            lik = kernel[first][i] * kernel[second][j]
            for ix, c in enumerate(cs):
                vals[ix] += c * lik
        j, a, jh, ah = vals
        rows.append((F(ah, a), 10 * jh <= j, j, 1, (first, second)))
        if (first, second) == (6, 0):
            specific = {"joint": str(F(jh, j)), "product": str(F(ah, a))}
    ref = next(
        r for r in generated if "candidate" in r["window"] and r["design"] == "two_full_bins"
    )["queries"][1]
    exact = score_contract(rows, F(0), F(1, 10))
    assert exact["mass"] == ref["mass"] and exact["unsafe_paths"] == ref["unsafe_paths"]
    results = {}
    for bits in [8, 12, 16, 24, 32, 48]:
        den = 2**bits
        # The receiver also knows the proposed action. This instance always releases.
        packed = [(F((v * den).__floor__(), den), h, j, c, w) for v, h, j, c, w in rows]
        r = score_contract(packed, F(0), F(1, 10))
        results[bits] = {k: float(F(v)) for k, v in r["mass"].items()}
    bad = [x for x, y, *_ in rows if not y]
    safe = [x for x, y, *_ in rows if y]
    return dict(
        checked=len(rows),
        witness_6_0=specific,
        actual_hull_result=exact,
        quantized=results,
        safe_extent=[str(min(safe)), str(max(safe))],
        unsafe_extent=[str(min(bad)), str(max(bad))],
        score_gap=float(min(safe) - max(bad)),
    )


def base_cases():
    # Gate predictions can coincide at fixed marginal score, and separated runs can be unequal.
    weights = [
        (F(1, 100), True, 2, 1, (0,)),
        (F(2, 100), False, 1, 1, (1,)),
        (F(2, 100), True, 3, 1, (2,)),
        (F(3, 100), True, 5, 1, (3,)),
        (F(4, 100), False, 1, 1, (4,)),
        (F(5, 100), True, 4, 1, (5,)),
    ]
    result = score_contract(weights, F(0), F(1, 10))
    xs = sorted({t[0] for t in weights})
    intvs = [(a, b) for a in xs for b in xs if a <= b]
    for B, key in [(1, "one_interval"), (2, "two_intervals"), (3, "all_intervals")]:
        vals = []
        for iv in combinations(intvs, B):
            acc = [r for r in weights if any(l <= r[0] <= h for l, h in iv)]
            if all(r[1] for r in acc):
                vals.append(sum(v[2] for v in acc))
        assert F(max(vals), 16) == F(result["mass"][key])
    assert F(result["mass"]["mixed_fiber_loss"]) == F(3, 16)
    # Brute-force oracle over vertices and two-point mixtures.
    rng = random.Random(107)
    nc = 0
    for _ in range(100):
        n = rng.randrange(1, 10)
        j = [rng.randrange(1, 60) for _ in range(n)]
        m = [rng.randrange(1, 60) for _ in range(n)]
        jh = [rng.randrange(x + 1) for x in j]
        mh = [rng.randrange(x + 1) for x in m]
        pts = list(
            zip([F(x, y) for x, y in zip(mh, m)], [F(10 * x - y, z) for x, y, z in zip(jh, j, m)])
        )
        candidates = [x for x, y in pts if y >= 0]
        for (x, y), (u, v) in combinations(pts, 2):
            if y * v < 0:
                candidates.append((x * v - u * y) / (v - y))
        want = min(candidates) if max(v for _, v in pts) > 0 else None
        assert want == left_cut(j, m, jh, mh, F(1, 10))
        nc += 1
    return dict(exact_cut_crosschecks=nc, three_interval_budget_checks=3, score_fixture=result)


def mirror():
    # Symmetric analytic nominal kernel; use integer distances and mirrored normalizers by construction.
    with localcontext() as c:
        c.prec = 70

        def k(z, d):
            d0 = min(d, 120 - d)
            den = sum(((-D(abs(j - d0)) / D("1.5")).exp() for j in range(121)), D(0))
            return D(".75") * (-D(abs(z - d)) / D("1.5")).exp() / den + D(".25") / D(121)

        n, f, g = 20, 60, 100
        h1 = (k(60, f) / k(60, n)) ** 2
        h0 = (k(n, f) * k(g, f)) / (k(n, n) * k(g, n))
        u = k(n, n) / k(n, g)
        risks = [(r + u) / ((1 + r) * (1 + u)) for r in (h0, h1)]
        assert risks[0] > D(".1") > risks[1]
        # Explicitly reconstruct four rays, including every state and each legal reading.
        for rd, ref in [([n, n, g, g], risks[0]), ([60] * 4, risks[1])]:
            mass = []
            for a, b in product((0, 1), repeat=2):
                s = [n if a else f if b else g, n if b else f if a else g] * 2
                mass.append(math.prod(k(z, c) for z, c in zip(rd, s)))
            assert abs((mass[1] + mass[3]) / sum(mass) - D(".5")) < D("1e-65")
            nw = [m * k(n, n if i >= 2 else g) for i, m in enumerate(mass)]
            assert abs((nw[1] + nw[3]) / sum(nw) - ref) < D("1e-65")
        return {
            k: str(v)
            for k, v in zip(["r0", "r1", "future_ratio", "risk0", "risk1"], [h0, h1, u, *risks])
        }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inp", type=Path, help="Nominal input directory")
    p.add_argument("out", type=Path, help="Output directory containing deep.json")
    a = p.parse_args()
    inp, out = a.inp, a.out
    gen = json.loads((out / "deep.json").read_bytes())
    save(
        out / "checks.json",
        dict(cases=base_cases(), mirror=mirror(), wire=brute_quantization(inp, gen)),
    )
