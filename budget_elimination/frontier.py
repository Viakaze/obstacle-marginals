"""Check the large-window marginalizer against direct world sums; aggregate the budget frontier."""

from argparse import ArgumentParser
from collections import Counter
from fractions import Fraction as F
from itertools import product
from math import ceil, prod
from pathlib import Path

import numpy as np

from budget import read, write
from wide import partition, one_hot
from engine import HIST, P


def check(root, out):
    record = read(out / "wide.json")["summary"]
    path = root / "all_candidate" / record["cohort"] / record["window"] / "input.npz"
    with np.load(path) as data:
        m = len(data["obs"])
        # Same recorded geometry and kernel, small enough for complete-world enumeration.
        d, b, obs = data["d"][:4, :, :m], data["b"][:m], data["obs"]
    weights = [P] * 4
    truth = [[0] * 6 for i in weights]
    for modes in product(range(6), repeat=4):
        depths = np.minimum.reduce([d[i, s] for i, s in enumerate(modes)])
        mass = prod(P[s] for s in modes) * prod(HIST[z][r] for z, r in zip(obs, depths))
        for i, s in enumerate(modes):
            truth[i][s] += mass
    for i in range(4):
        computed = [
            partition(d, b, obs, one_hot(weights, i, s), [HIST] * m)[0]
            for s in range(6)
        ]
        assert [F(x, sum(computed)) for x in computed] == [
            F(x, sum(truth[i])) for x in truth[i]
        ]

    rows = read(out / "road_pairs.json")
    result = []
    for b in range(6):
        stable = Counter()
        answers = Counter()
        by = {}
        for r in rows:
            method = (
                "exact" if r["signature_fields"] <= b else "osc_plus" if b else "free"
            )
            ok = r["counts"][method]
            observed = r["observed"][method]
            stable.update(bins=ok, menus=int(ok == 121), measured=int(observed))
            angles = 121 if method == "exact" else ok
            answers.update(
                bins=angles,
                menus=int(angles == 121),
                measured=int(method == "exact" or observed),
            )
            by[method] = by.get(method, 0) + 1
        result.append(dict(cap=b, stable=stable, answers=answers, encoders=by))
    pair_bounds = read(root / "geometry_marginal_bounds" / "per_pair.json")
    margins = [abs(F(r["b"]) - F(1, 10)) for r in pair_bounds]
    sorted_margins = sorted(margins)
    edges = [sorted_margins[ceil(k * len(pair_bounds) / 4) - 1] for k in (1, 2, 3)]
    quartiles = []
    for i in range(4):
        group = [
            r
            for r, m in zip(pair_bounds, margins)
            if (i == 0 or m > edges[i - 1]) and (i == 3 or m <= edges[i])
        ]
        quartiles.append(
            dict(
                pairs=len(group),
                menus={
                    k: sum(not r["unresolved"][k] for r in group)
                    for k in ("frechet", "path", "sharp")
                },
            )
        )
    write(
        out / "margin_quartiles.json",
        dict(quartiles=quartiles, edges=list(map(float, edges))),
    )
    write(
        out / "frontier.json",
        dict(budgets=result, checked_marginals=len(weights) * 6, small_world_count=6**4),
    )


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="Extracted budget_elimination data directory")
    p.add_argument("output", type=Path, help="Output directory")
    args = p.parse_args()
    check(args.data, args.output)
