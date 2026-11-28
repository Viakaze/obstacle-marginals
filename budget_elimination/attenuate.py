"""Check path certificates against complete-world weights and road forest probes."""

from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import isqrt

GRID = 2**144


def sqrt_upper(x):
    n, d = x.numerator, x.denominator
    k = isqrt((GRID**2 * n) // d)
    return F(k + (k * k * d < GRID**2 * n), GRID)


def coefficient(r):
    """Dyadic rational upper bound for tanh(abs(log(r))/4)."""
    s = sqrt_upper(max(r, 1 / r))
    k = (s - 1) / (s + 1)
    return F(-(-k.numerator * GRID // k.denominator), GRID)


def pair_coeff(table):
    ratios = (
        tuple(F(int(a), int(b)) for a, b in zip(u, v))
        for u, v in combinations(table, 2)
    )
    return coefficient(max(max(col) / min(col) for col in ratios))


def path(a, b, factors):
    edges = defaultdict(list)
    for i, j in factors:
        edges[i].append(j)
        edges[j].append(i)
    stack = [(a, ())]
    visited = {a}
    while stack:
        end, walk = stack.pop()
        if end == b:
            return walk
        for nxt in edges[end]:
            if nxt not in visited:
                visited.add(nxt)
                stack.append((nxt, walk + (tuple(sorted((end, nxt))),)))
    return None
