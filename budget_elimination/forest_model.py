"""Categorical forest applicability analysis on isolated measured returns."""

from collections import defaultdict
from fractions import Fraction
from functools import reduce
from itertools import combinations
from math import gcd

import numpy as np


PRIOR = np.array([2, 8, 2, 2, 3, 3], dtype=object)


def primitive(values):
    """Remove a single common positive scale from an integer table."""
    return values // reduce(gcd, values.flat)


def kernels():
    grid = np.arange(121)
    shape = np.exp(-np.abs(grid[:, None] - grid[None, :]) / 1.5)
    history = 0.75 * shape / shape.sum(axis=0, keepdims=True) + 0.25 / 121
    future = 0.75 * (shape / shape.sum(axis=0)) + 0.25 / 121

    def as_int(table):
        scaled = []
        for row in table:
            pairs = [x.as_integer_ratio() for x in row]
            scale = max(b for a, b in pairs)
            scaled.append([a * (scale // b) for a, b in pairs])
        return np.array(scaled, dtype=object)

    return as_int(history), as_int(future)


def local_table(values, n):
    tensor = values.reshape((6,) * n)
    axes = tuple(i for i in range(n) if np.any(tensor != np.take(tensor, [0], axis=i)))
    pattern = tuple(slice(None) if i in axes else 0 for i in range(n))
    return axes, tensor[pattern]


def history_model(data, kernel):
    worlds = data["world"]
    n = worlds.shape[1]
    assert np.array_equal(worlds, np.array(list(np.ndindex((6,) * n))).reshape(6**n, n))
    masses = PRIOR[worlds].prod(axis=1)
    unary = [PRIOR.copy() for _ in range(n)]
    pairs = {}
    higher = []
    for z, bins in zip(data["prefix_obs"], data["prefix_bins"].T):
        values = kernel[z, bins]
        axes, fact = local_table(values, n)
        if not axes:
            continue
        masses *= values // reduce(gcd, set(values))
        fact = primitive(fact)
        if len(axes) == 1:
            unary[axes[0]] *= fact
        elif len(axes) == 2:
            pairs[axes] = fact * pairs.get(axes, 1)
        else:
            higher.append(axes)
    for e, fac in list(pairs.items()):
        if np.all(fac * fac[0, 0] == np.outer(fac[:, 0], fac[0, :])):
            unary[e[0]] *= primitive(fac[:, 0])
            unary[e[1]] *= primitive(fac[0, :])
            del pairs[e]
    posterior = np.array(
        [float(Fraction(x, sum_mass)) for sum_mass in [masses.sum()] for x in masses]
    )
    assert np.allclose(posterior, data["posterior"], rtol=1e-11, atol=1e-13)
    posterior_error = float(np.abs(posterior - data["posterior"]).max())
    return masses, [primitive(v) for v in unary], pairs, higher, posterior_error


def component(start, links):
    reached = {start}
    stack = [start]
    while stack:
        node = stack.pop()
        for other in links[node] - reached:
            reached.add(other)
            stack.append(other)
    return reached


def forest_table(a, b, unary, edges, higher):
    links = defaultdict(set)
    for scope in [*edges, *higher]:
        for i, j in combinations(scope, 2):
            links[i].add(j)
            links[j].add(i)
    left, right = component(a, links), component(b, links)
    inside = left | right
    if any(inside.intersection(scope) for scope in higher):
        return None
    connected = b in left
    nedges = sum(len(links[i]) for i in inside) // 2
    if nedges != len(inside) - (1 if connected else 2):
        return None

    def weight(node, parent, fixed_b=None):
        v = unary[node].copy()
        if node == b and fixed_b is not None:
            v[np.arange(6) != fixed_b] = 0
        for child in links[node] - {parent}:
            edge = (min(node, child), max(node, child))
            factor = edges[edge] if node < child else edges[edge].T
            v *= factor @ weight(child, node, fixed_b)
        return v

    if connected:
        table = np.column_stack([weight(a, None, mode) for mode in range(6)])
    else:
        table = np.outer(weight(a, None), weight(b, None))
    return connected, primitive(table)
