"""Compare paired single-probe and corridor queries across range-likelihood kernels."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction
from itertools import combinations
from pathlib import Path
import json
from attenuate import coefficient as exact_coeff
from sharp import sharp_interval as sharp

import numpy as np

from road import kernel, read, GUARD
from integer_actions import integers, primitive

LD = np.longdouble


def local(values, n):
    table = values.reshape((6,) * n)
    scope = tuple(i for i in range(n) if np.any(table != np.take(table, [0], axis=i)))
    return scope, table[tuple(slice(None) if i in scope else 0 for i in range(n))]


def model(d, hist):
    world = d["world"]
    n = world.shape[1]
    mass = np.prod(np.array([2, 8, 2, 2, 3, 3], dtype=object)[world], axis=1)
    edges = {}
    higher = []
    for z, depth in zip(d["prefix_obs"], d["prefix_bins"].T):
        likelihood = hist[z][depth]
        scope, factor = local(likelihood, n)
        if len(scope) == 2:
            edges[scope] = edges.get(scope, 1) * factor
        elif len(scope) > 2:
            higher.append(scope)
        mass *= primitive(likelihood)
    coeff = {}
    gammas = {}
    for edge, table in edges.items():
        if np.array_equal(table * table[0, 0], np.outer(table[:, 0], table[0, :])):
            continue
        # Max ratio across rows/columns in exact arithmetic. The final coefficient
        # feeds a numerical sensitivity sweep with a separate gate tolerance.
        gamma = Fraction(1)
        for x, y in combinations(table, 2):
            ratios = [Fraction(a, b) for a, b in zip(x, y)]
            gamma = max(gamma, max(ratios) / min(ratios))
        gammas[edge] = gamma
        coeff[edge] = (
            float(np.tanh(0.25 * float(np.log(float(gamma)))))
            if gamma < 10**300
            else 1.0
        )
    return mass, coeff, higher, gammas


def path_strength(a, b, edges, higher):
    neighbors = defaultdict(set)
    for scope in [*edges, *higher]:
        for x, y in combinations(scope, 2):
            neighbors[x].add(y)
            neighbors[y].add(x)

    def walk(start):
        parent = {start: None}
        todo = [start]
        while todo:
            node = todo.pop()
            for j in neighbors[node] - parent.keys():
                parent[j] = node
                todo.append(j)
        return parent

    prev = walk(a)
    inside = set(prev) | set(walk(b))
    if any(inside.intersection(s) for s in higher):
        return None
    connected = b in prev
    if sum(len(neighbors[s]) for s in inside) // 2 != len(inside) - (
        1 if connected else 2
    ):
        return None
    if not connected:
        return False, 0.0
    h = 1
    while prev[b] is not None:
        h *= edges[tuple(sorted((b, prev[b])))]
        b = prev[b]
    return True, h


def limits(w, b, h, likes):
    if h == 0:
        return b, b
    den = likes @ w
    A = max(0, (b + h - 1) / h)
    B = min(1, b / h)
    result = []
    for largest in (False, True):
        order = np.argsort(-likes if largest else likes, axis=1)
        ranked_w = w[order]
        ranked_k = np.take_along_axis(likes, order, axis=1)
        eligible = likes > den[:, None] if largest else likes < den[:, None]
        mass = np.clip(eligible @ w, A, B)
        left = np.cumsum(ranked_w, axis=1) - ranked_w
        take = np.minimum(ranked_w, np.maximum(0, mass[:, None] - left))
        result.append(b + h * ((take * ranked_k).sum(axis=1) / den - mass))
    return result


def run(cohort, out):
    groups = defaultdict(list)
    for row in read(cohort / "pairs.json"):
        if row["kind"] == "single":
            groups[row["window"]].append(row)
    assert sum(map(len, groups.values())) == 700
    gains = []
    result = []
    for eps in (0.25, 0.10, 0.01):
        for scale in (0.25, 0.75, 1.5):
            h = np.array([integers(l) for l in kernel(eps, scale, True)], dtype=object)
            law = kernel(eps, scale).astype(LD)
            counts = Counter(fixed_pairs=700)
            for wid, rows in groups.items():
                with np.load(cohort / "geometry" / wid / "model.npz") as bundle:
                    d = dict(bundle)
                mass, edges, higher, gammas = model(d, h)
                world = d["world"]
                n = world.shape[1]
                for row in rows:
                    event = d["ev"][:, row["q"]]
                    qobj, _ = local(event, n)
                    probe, depth = local(d["bins"][:, row["slot"]], n)
                    a, b = probe[0], qobj[0]
                    path = path_strength(a, b, edges, higher)
                    if path is None:
                        counts["ineligible"] += 1
                        continue
                    connected, H = path
                    scope = "linked" if connected else "disconnected"
                    w = np.array(
                        [
                            float(Fraction(sum(mass[world[:, a] == i]), sum(mass)))
                            for i in range(6)
                        ],
                        dtype=LD,
                    )
                    t = np.array(
                        [
                            float(
                                Fraction(
                                    sum(mass[(world[:, a] == i) & event]),
                                    sum(mass[world[:, a] == i]),
                                )
                            )
                            for i in range(6)
                        ],
                        dtype=LD,
                    )
                    w /= w.sum()
                    risk = w @ t
                    likes = law[:, depth]
                    exact = (likes @ (w * t)) / (likes @ w)
                    lo, hi = limits(w, risk, 1, likes)
                    L, U = limits(w, risk, H, likes)
                    assert np.all((L - GUARD <= exact) & (U + GUARD >= exact))
                    agree_min = hi < 0.1 - GUARD if risk <= 0.1 else lo > 0.1 + GUARD
                    agree_joint = U < 0.1 - GUARD if risk <= 0.1 else L > 0.1 + GUARD
                    full0 = bool(np.all(agree_min))
                    full1 = bool(np.all(agree_joint))
                    if eps == 0.25 and scale == 0.75:
                        assert (full0, full1, connected) == (
                            row["all_bins"]["marginal"],
                            row["all_bins"]["joint_bound"],
                            row["connected"],
                        )
                    if connected and full1 and not full0:
                        precise = {edge: exact_coeff(g) for edge, g in gammas.items()}
                        _, exact_h = path_strength(a, b, precise, higher)
                        xw = [int(sum(mass[world[:, a] == i])) for i in range(6)]
                        exact_risk = Fraction(sum(mass[event]), sum(mass))

                        def cert(oscill):
                            exact_flags = []
                            for l in kernel(eps, scale)[:, depth]:
                                lo, hi = sharp(xw, integers(l), exact_risk, oscill)
                                exact_flags.append(
                                    hi <= Fraction(1, 10)
                                    if exact_risk <= Fraction(1, 10)
                                    else lo > Fraction(1, 10)
                                )
                            return sum(exact_flags)

                        old, combined = cert(1), cert(exact_h)
                        assert old < 121 and combined == 121
                        gains.append(
                            dict(
                                e=eps,
                                b=scale,
                                id=wid,
                                q=row["q"],
                                slot=row["slot"],
                                exact_marginal_bins=old,
                                exact_combined_bins=combined,
                            )
                        )
                    counts.update(
                        {
                            scope + "_pairs": 1,
                            scope + "_marginal": int(full0),
                            scope + "_combined": int(full1),
                            scope + "_gain": int(full1 and not full0),
                        }
                    )
            result.append(dict(e=eps, b=scale, **counts))
    (out / "forest_gains.json").write_text(json.dumps(gains, indent=1) + "\n")
    (out / "forest_grid.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cohort", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    run(args.cohort, args.output)
