"""Range kernels and factor scopes for the road model."""

import numpy as np

SINGLE = np.array([0.1, 0.4, 0.1, 0.1, 0.15, 0.15])


def kernel(epsilon, scale_m, historical=False):
    bins = np.arange(121)
    density = np.exp(-abs(bins[:, None] - bins[None, :]) * 0.5 / scale_m)
    column_mass = density.sum(axis=0)
    signal = (
        (1 - epsilon) * density / column_mass
        if historical
        else (1 - epsilon) * (density / column_mass)
    )
    law = signal + epsilon / 121
    assert np.max(abs(law.sum(axis=0) - 1)) < 1.0e-13
    return law


def scopes(table, n):
    """Variables on which each recorded deterministic column can depend."""
    values = table.reshape((6,) * n + (-1,))
    return np.array(
        [np.any(np.diff(values.astype(int), axis=i), axis=tuple(range(n))) for i in range(n)],
        dtype=bool,
    ).reshape(n, table.shape[1])


def exposure(history, future, event):
    n = len(event)
    groups = [{i} for i in range(n)]

    def merge(parts, active):
        linked = [s for s in parts if s & active]
        return [s for s in parts if not (s & active)] + [active.union(*linked)]

    for column in history.T:
        groups = merge(groups, set(np.flatnonzero(column)))
    expanded = list(groups)
    future_objects = set()
    for column in future.T:
        active = set(np.flatnonzero(column))
        future_objects.update(active)
        expanded = merge(expanded, active)
    event_objects = set(np.flatnonzero(event))
    relevant = set().union(*(s for s in expanded if s & event_objects))
    exposed = relevant & (event_objects | future_objects)
    return all(len(s & exposed) <= 1 for s in groups)
