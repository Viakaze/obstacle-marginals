"""Group packet masses and compute exact rational cutoffs."""

from collections import defaultdict
from fractions import Fraction
import math

from interval_reader import check_dual, wire_endpoint


def grouped(bins, events, joint, product):
    groups = defaultdict(lambda: [0, 0, [0] * 9, [0] * 9])
    for sig, mask, pj, pa in zip(bins.tolist(), events.tolist(), joint, product):
        row = groups[tuple(sig)]
        row[0] += pj
        row[1] += pa
        for q, occupied in enumerate(mask):
            if occupied:
                row[2][q] += pj
                row[3][q] += pa
    return list(groups.values())


def wire(groups, scorer, q):
    universal, kind, left, right, _ = scorer(groups, q)
    if universal:
        # sign_type and positive proportionality on signed columns, checked by scorer
        return math.inf, -math.inf
    if kind == "hold":
        return -math.inf, -math.inf
    if kind == "release":
        return math.inf, math.inf
    left, right = wire_endpoint(left, True), wire_endpoint(right, False)
    xs = [Fraction(ac[q], a) for _, a, _, ac in groups]
    ys = [Fraction(10 * pc[q] - p, a) for p, a, pc, _ in groups]
    check_dual(xs, ys, left)
    check_dual([-x for x in xs], [-y for y in ys], -right)
    return left, right
