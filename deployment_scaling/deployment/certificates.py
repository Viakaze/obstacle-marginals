"""Exact convex-hull gate certificates."""

from fractions import Fraction


def integers(values):
    pairs = [float(x).as_integer_ratio() for x in values]
    scale = max(den for _, den in pairs)
    return [num * (scale // den) for num, den in pairs]


def convex_hull(points):
    """Monotone chain with exact rational coordinates, incl. collinear degeneracies."""
    points = sorted(set(points))
    if len(points) <= 2:
        return points

    def chain(iterable):
        hull = []
        for x, y in iterable:
            while len(hull) >= 2:
                x0, y0 = hull[-2]
                x1, y1 = hull[-1]
                if (x1 - x0) * (y - y0) > (y1 - y0) * (x - x0):
                    break
                hull.pop()
            hull.append((x, y))
        return hull

    return chain(points)[:-1] + chain(reversed(points))[:-1]


def sign_type(nums):
    if max(nums) <= 0:
        return "release"
    if min(nums) >= 0:
        return "hold"
    return "mixed"


def score_certificate(groups, q):
    # x is projected risk. y differs from the true signed numerator divided
    # by projected evidence by a positive scale independent of signature.
    xs, ys, u = [], [], []
    for p, a, pc, ac in groups:
        xs.append(Fraction(ac[q], a))
        ys.append(Fraction(10 * pc[q] - p, a))
        u.append(Fraction(10 * ac[q] - a, a))
    st, su = sign_type(ys), sign_type(u)
    if st != "mixed":
        universal = st == su
        # Positive-only arrival likelihood makes st='hold' valid even when
        # zero rows are present. A true zero signed vector is always release.
        return universal, st, None, None, 0
    a0, b0 = next((a, b) for a, b in zip(ys, u) if a != 0)
    universal = su == "mixed" and a0 * b0 > 0 and all(a * b0 == b * a0 for a, b in zip(ys, u))
    h = convex_hull(list(zip(xs, ys)))
    cuts = []
    for i, (x0, y0) in enumerate(h):
        x1, y1 = h[(i + 1) % len(h)]
        if (y0 < 0 < y1) or (y1 < 0 < y0):
            cuts.append((x0 * y1 - x1 * y0) / (y1 - y0))
    hold_min = min(cuts + [x for x, y in h if y >= 0])
    release_max = max(cuts + [x for x, y in h if y <= 0])
    return universal, st, hold_min, release_max, len(h)
