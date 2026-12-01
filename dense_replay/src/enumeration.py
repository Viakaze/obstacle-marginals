"""Reference enumeration of compact independent components."""

from fractions import Fraction as F
from functools import reduce
from math import gcd

import numpy as np

P = (2, 8, 2, 2, 3, 3)
CAP = 1296


def groups(mask):
    remaining = [{i} for i in range(len(mask))]
    for hit in mask.T:
        scope = set(map(int, np.flatnonzero(hit)))
        if not scope:
            continue
        linked = [x for x in remaining if x & scope]
        remaining = [x for x in remaining if not x & scope] + [set.union(*linked)]
    return sorted((sorted(v) for v in remaining), key=lambda item: item[0])


def equivalents(d, h):
    classes = {}
    for i in range(6):
        key = (d[i].tobytes(), h[i].tobytes())
        if key not in classes:
            classes[key] = [i, 0]
        classes[key][1] += P[i]
    return list(classes.values())


def laws():
    g = np.arange(121)
    raw = np.exp(-abs(g[:, None] - g[None, :]) / 1.5)
    out = []
    for law in (
        0.75 * raw / raw.sum(axis=0, keepdims=True) + 0.25 / 121,
        0.75 * (raw / raw.sum(axis=0)) + 0.25 / 121,
    ):
        A = []
        for row in law:
            ratios = [float(x).as_integer_ratio() for x in row]
            highest = max(x[1] for x in ratios)
            A.append([a * (highest // b) for a, b in ratios])
        out.append(np.array(A, dtype=object))
    return out


def compact_worlds(group, d, h, bg, obs, arr, classes, K):
    sizes = [len(classes[i]) for i in group]
    coords = np.indices(sizes).reshape(len(group), -1).T
    depth = np.broadcast_to(bg, (len(coords), len(bg))).copy()
    event = np.zeros((len(coords), 9), bool)
    p = np.ones(len(coords), dtype=object)
    for i, j in enumerate(group):
        ids, weights = zip(*classes[j])
        idx = np.array(ids)[coords[:, i]]
        depth = np.minimum(depth, d[j, idx])
        event |= h[j, idx]
        p *= np.array(weights, dtype=object)[coords[:, i]]
    for z, depth_col in zip(obs, depth.T):
        l = K[0][z, depth_col]
        p *= l // reduce(gcd, l)
    a = np.ones(len(coords), dtype=object)
    for i, k in enumerate(sizes):
        marg = [sum(p[coords[:, i] == m]) for m in range(k)]
        a *= np.array(marg, dtype=object)[coords[:, i]] // reduce(gcd, marg)
    ans = []
    for t in range(len(arr) + 1):
        if t:
            j, z = arr[t - 1]
            l = K[1][z, depth[:, len(obs) + j]]
            l = l // reduce(gcd, l)
            p *= l
            a *= l
        ans.append(
            [[F(sum(mass[~hit]), sum(mass)) for hit in event.T] for mass in (p, a)]
        )
    return ans
