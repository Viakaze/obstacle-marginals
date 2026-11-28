"""Exact one-beam risk limits for given probe marginals, event mass, and oscillation."""

from fractions import Fraction as F


def sharp_interval(weights, likes, b, h):
    """Both extrema of E[theta | reading] for E[theta]=b, 0<=theta<=1, osc(theta)<=h.

    Inputs use positive integers or Fractions; weights need not sum to one.
    The solver uses two fractional-knapsack optimizations over one sorted order.
    """
    weights, likes = tuple(weights), tuple(likes)
    b, h = F(b), F(h)
    if (
        not weights
        or len(weights) != len(likes)
        or min(weights) <= 0
        or min(likes) <= 0
    ):
        raise ValueError("Each positive probe weight needs a positive likelihood")
    if not (0 <= b <= 1 and 0 <= h <= 1):
        raise ValueError("Risk and oscillation bound must lie in [0,1]")
    if h == 0 or b == 0 or b == 1:
        return b, b
    weight = sum(weights)
    den = sum(w * l for w, l in zip(weights, likes))
    low_mass = max(0, (b + h - 1) * weight / h)
    high_mass = min(weight, b * weight / h)
    order = sorted(range(len(weights)), key=likes.__getitem__)

    def extreme(indices, rising):
        # The slope of the centered objective changes sign at the mean likelihood.
        ideal = sum(
            w
            for w, l in zip(weights, likes)
            if (l * weight > den if rising else l * weight < den)
        )
        mass = min(high_mass, max(low_mass, ideal))
        remaining = mass
        weighted = 0
        for i in indices:
            take = min(remaining, weights[i])
            weighted += take * likes[i]
            remaining -= take
            if not remaining:
                break
        return b + h * (F(weighted, den) - F(mass, weight))

    return extreme(order, False), extreme(reversed(order), True)
