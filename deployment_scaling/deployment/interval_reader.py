"""Outward-rounded wire endpoints, dual verification, and interval gate decisions."""

from fractions import Fraction
import math

TAU = Fraction(1, 10)


def decide(low, high, release_cut, hold_cut):
    """Return symmetric agreement and the one-sided implication for this event."""
    release = Fraction(float(high)) <= TAU
    hold = Fraction(float(low)) > TAU
    release_proved = release and high < release_cut
    return release_proved or (hold and low > hold_cut), hold or release_proved


def check_dual(xs, ys, cut):
    """Verify y>=0 implies x>=cut via x-cut>=lambda*y, lambda>=0."""
    c = Fraction(cut)
    lower = max([Fraction(0)] + [(x - c) / y for x, y in zip(xs, ys) if y < 0])
    upper = min((x - c) / y for x, y in zip(xs, ys) if y > 0)
    assert lower <= upper and all(x - c >= lower * y for x, y in zip(xs, ys))


def wire_endpoint(value, lower):
    binary = float(value)
    if (lower and Fraction(binary) > value) or (not lower and Fraction(binary) < value):
        return math.nextafter(binary, -math.inf if lower else math.inf)
    return binary
