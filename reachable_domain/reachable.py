"""Exact finite-sensor release contracts. Masses use a common integer denominator."""

from fractions import Fraction
from functools import reduce
import math
from collections import defaultdict


def integers(raw):
    pairs = [float(x).as_integer_ratio() for x in raw]
    den = max(v for u, v in pairs)
    return [u * (den // v) for u, v in pairs], den


def primitive(row):
    scale = reduce(math.gcd, row)
    return tuple(v // scale for v in row), scale


def responses(sig, slot, kernel):
    """Group observations proportional on the listed depth signatures."""
    result = {}
    for z, col in enumerate(kernel):
        key, g = primitive(tuple(col[s[slot]] for s in sig))
        if key in result:
            result[key][0] += g
            result[key][1] += 1
        else:
            result[key] = [g, 1, z]
    return result


def advance(states, classes):
    rows = {}
    for prev, (coeff, paths, wit) in states.items():
        for factor, (c, m, z) in classes.items():
            row, g = primitive(tuple(a * b for a, b in zip(prev, factor)))
            if row in rows:
                rows[row][0] += coeff * c * g
                rows[row][1] += paths * m
            else:
                rows[row] = [coeff * c * g, paths * m, wit + (z,)]
    return rows


def dot(left, right):
    return sum(a * b for a, b in zip(left, right))


def left_cut(joint, prod, j_hit, p_hit, tau):
    """The lower x at the closed convex hull's first intersection with y>=0."""
    a, b = tau.numerator, tau.denominator
    points = sorted(
        {
            (Fraction(q, v), Fraction(b * j - a * w, v))
            for w, v, j, q in zip(joint, prod, j_hit, p_hit)
        }
    )
    if max(y for x, y in points) <= 0:
        return None  # no strictly holding mixture at all
    hull = []
    for point in points:
        x, y = point
        while len(hull) >= 2:
            x0, y0 = hull[-2]
            x1, y1 = hull[-1]
            if (x1 - x0) * (y - y0) < (y1 - y0) * (x - x0):
                break
            hull.pop()
        hull.append(point)
    candidates = [x for x, y in points if y >= 0]
    for (x, y), (v, w) in zip(hull, hull[1:]):
        if y * w < 0:
            candidates.append((x * w - v * y) / (w - y))
    return min(candidates)


def score_contract(rows, cut, tau):
    """Rows are (projected risk, joint release?, predictive weight, path count, witness)."""
    groups = defaultdict(lambda: [0, 0, 0, 0])
    joint_only = 0
    total = 0
    path_total = 0
    path_joint_only = 0
    witness = None
    for x, release, w, n, z in rows:
        path_total += n
        total += w
        if x > tau:
            joint_only += w * release
            path_joint_only += n * release
            continue
        g = groups[x]
        direction = int(not release)
        g[direction] += w
        g[direction + 2] += n
        if not release and witness is None:
            witness = list(z)
    safe_runs = []
    run = 0
    unsafe_mass = 0
    collision_loss = 0
    first_bad = None
    first_observed_unsafe = None
    hull_mass = 0
    release_mass = 0
    n_unsafe = 0
    for x, (safe, unsafe, ns, nu) in sorted(groups.items()):
        release_mass += safe + unsafe
        if cut is None or x < cut:
            assert not unsafe
            hull_mass += safe
        if unsafe:
            unsafe_mass += unsafe
            n_unsafe += nu
            collision_loss += safe
            if first_bad is None:
                first_bad = x
                first_observed_unsafe = run
            if run:
                safe_runs.append(run)
            run = 0
        else:
            run += safe
    if run:
        safe_runs.append(run)
    first = first_observed_unsafe if first_bad is not None else release_mass
    sorted_runs = sorted(safe_runs, reverse=True)
    optimal = sum(sorted_runs)
    assert optimal == release_mass - unsafe_mass - collision_loss
    assert hull_mass <= first <= sum(sorted_runs[:1]) <= sum(sorted_runs[:2]) <= optimal
    masses = dict(
        release=release_mass,
        unsafe_release=unsafe_mass,
        joint_only_release=joint_only,
        mixed_fiber_loss=collision_loss,
        hull=hull_mass,
        halfline=first,
        one_interval=sum(sorted_runs[:1]),
        two_intervals=sum(sorted_runs[:2]),
        all_intervals=optimal,
    )
    return dict(
        mass={k: str(Fraction(v, total)) for k, v in masses.items()},
        paths=path_total,
        unsafe_paths=n_unsafe,
        joint_only_paths=path_joint_only,
        safe_runs=len(safe_runs),
        scores=len(groups),
        first_bad=str(first_bad),
        witness=witness,
    )


def tables(worlds, events, bins, joint, slots):
    n = len(worlds[0])
    marg = [defaultdict(int) for _ in range(n)]
    for w, m in zip(worlds, joint):
        for i, k in enumerate(w):
            marg[i][k] += m
    rows = {}
    for w, event, s, j in zip(worlds, events, bins, joint):
        a = math.prod(v[k] for k, v in zip(w, marg))
        key = tuple(s[:slots])
        if key not in rows:
            rows[key] = [0, 0, [0] * len(event), [0] * len(event)]
        ent = rows[key]
        ent[0] += j
        ent[1] += a
        for q, v in enumerate(event):
            if v:
                ent[2][q] += j
                ent[3][q] += a
    return list(rows), list(rows.values())


def compile_depth(sig, groups, kernel, depth, tau=Fraction(1, 10)):
    state = {tuple([1] * len(sig)): [1, 1, ()]}
    growth = []
    for j in range(depth):
        cols = responses(sig, j, kernel)
        state = advance(state, cols)
        growth.append((len(cols), len(state)))
    jmass, amass, jh, ah = list(zip(*groups))
    total = sum(jmass)
    norm = sum(k[0] for k in kernel)
    assert all(sum(k[s] for k in kernel) == norm for s in set(v for row in sig for v in row))
    packet = []
    for q, (jhit, ahit) in enumerate(zip(zip(*jh), zip(*ah))):
        cut = left_cut(jmass, amass, jhit, ahit, tau)
        packet.append([cut, []])
    sum_w = 0
    a, b = tau.numerator, tau.denominator
    for vec, (scale, count, wit) in state.items():
        denom = dot(amass, vec)
        jm = dot(jmass, vec)
        weight = jm * scale
        sum_w += weight
        for q, (jhit, ahit) in enumerate(zip(zip(*jh), zip(*ah))):
            x = Fraction(dot(ahit, vec), denom)
            yes = b * dot(jhit, vec) <= a * jm
            packet[q][1].append((x, yes, weight, count, wit))
    assert sum_w == total * norm**depth
    assert sum(v[1] for v in state.values()) == len(kernel) ** depth
    return dict(growth=growth, queries=[score_contract(r, cut, tau) for cut, r in packet])
