"""Exact signed-gate handoff via unnormalised component clearance tables."""

from fractions import Fraction
from math import prod
import json
import zlib
import numpy as np

P = (2, 8, 2, 2, 3, 3)


def kernel(historical=False):
    shape = np.exp(-np.abs(np.subtract.outer(np.arange(121), np.arange(121))) / 1.5)
    probs = (
        0.75 * shape / shape.sum(axis=0)
        if historical
        else 0.75 * (shape / shape.sum(axis=0))
    ) + 0.25 / 121
    out = []
    for row in probs:
        pairs = [x.as_integer_ratio() for x in row]
        scale = max(den for _, den in pairs)
        out.append([num * (scale // den) for num, den in pairs])
    return out


LAW = kernel()
HIST = kernel(True)


def components(d, b):
    n = len(d)
    parent = list(range(n))
    var = (d < b).any(axis=1)

    def root(i):
        while i != parent[i]:
            i = parent[i]
        return i

    for ray in var.T:
        inds = np.flatnonzero(ray)
        for val in inds[1:]:
            parent[root(int(val))] = root(int(inds[0]))
    groups = {}
    for i in range(n):
        groups.setdefault(root(i), []).append(i)
    return list(groups.values())


def receive(msg, readings):
    pkg = json.loads(zlib.decompress(msg))
    results = []
    for t in range(len(readings) + 1):
        clear = [1] * 9
        den = 1
        for ids, table in pkg["parts"]:
            slots = [(ids.index(j), z) for j, z in readings[:t] if j in ids]
            sums = [0] * 10
            for key, masses in table:
                w = prod(LAW[z][key[j]] for j, z in slots)
                for k, v in enumerate(masses):
                    sums[k] += w * v
            den *= sums[0]
            clear = [p * c for p, c in zip(clear, sums[1:])]
        risks = [float(Fraction(den - c, den)) for c in clear]
        results.append(
            dict(
                gate=[10 * (den - c) <= den for c in clear],
                risks=risks,
                ties=[10 * (den - c) == den for c in clear],
            )
        )
    return results
