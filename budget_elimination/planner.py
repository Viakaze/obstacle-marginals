"""Exact finite-world integration for a chance-constrained shortest path with a side view."""

import argparse
import heapq
import json
from itertools import product
from pathlib import Path

import numpy as np

from road import kernel, norm, cutoffs, THRESHOLD, GUARD

A, B = np.array([[4.0, 0.0], [4.5, 0.0]])
START, VIEW, TURN, OUT, TOP, GOAL = np.array(
    [[4.5, -2.0], [5.5, -1.0], [4.5, -0.5], [6.5, -1.0], [6.5, 2.0], [4.5, 2.0]]
)
POINTS = [START, VIEW, TURN, OUT, TOP, GOAL]
EDGES = [(0, 5), (0, 1), (1, 2), (2, 5), (1, 3), (3, 4), (4, 5)]
RADIUS = 0.18
ROBOT_RADIUS = 0.08


def bin_index(depth):
    return int(np.clip(np.floor(2 * depth + 0.5), 0, 120))


def ray_depth(origin, direction, present):
    direction = direction / np.linalg.norm(direction)
    nearest = 60.0
    for center, active in zip((A, B), present):
        if not active:
            continue
        delta = center - origin
        projection = direction @ delta
        normal2 = delta @ delta - projection**2
        if normal2 <= RADIUS**2:
            hit = projection - np.sqrt(max(0.0, RADIUS**2 - normal2))
            if hit >= 0:
                nearest = min(nearest, hit)
    return bin_index(nearest)


def contact(start, end, present):
    path = end - start
    for center, active in zip((A, B), present):
        fraction = np.clip((center - start) @ path / (path @ path), 0.0, 1.0)
        if (
            active
            and np.linalg.norm(center - start - fraction * path)
            <= RADIUS + ROBOT_RADIUS
        ):
            return True
    return False


def shortest_first(start, direct_allowed):
    # Only two alternative routes at each decision point. Test their whole-sweep
    # risk; testing individual graph edges could spend the same budget twice.
    shortcuts = {(0, 5), (1, 2)}
    queue = [(0.0, start, None)]
    while queue:
        distance, node, first = heapq.heappop(queue)
        if node == 5:
            return first
        for a, b in EDGES:
            if a != node:
                continue
            if (a, b) in shortcuts and not direct_allowed[a]:
                continue
            length = np.linalg.norm(POINTS[b] - POINTS[a])
            heapq.heappush(queue, (distance + length, b, b if first is None else first))
    raise AssertionError("detour must be available")


def simulator(u, association, use_history=True, history_bin=9):
    # A shared pose offset applies to both viewpoints and the executed path.
    offsets = [0.0] if u == 0 else [-u, 0.0, u]
    worlds = list(product((0, 1), (0, 1), offsets))
    pa, pb = 0.35, 0.05
    indep = pa * pb
    ext = min(pa, pb) if association >= 0 else max(0.0, pa + pb - 1)
    p11 = indep + abs(association) * (ext - indep)
    prior_obj = {
        (0, 0): 1 - pa - pb + p11,
        (0, 1): pb - p11,
        (1, 0): pa - p11,
        (1, 1): p11,
    }
    law = kernel(0.25, 0.75)
    prior = np.array([prior_obj[a, b] / len(offsets) for a, b, _ in worlds])
    h = np.array(
        [ray_depth(np.zeros(2), np.array([1.0, 0.0]), (a, b)) for a, b, _ in worlds]
    )
    likelihood = law[history_bin, h] if use_history else np.ones(len(worlds))
    hist_probability = float(prior @ likelihood)
    p = norm(prior * likelihood)
    obj1 = sum(w * a for w, (a, _, _) in zip(p, worlds))
    obj2 = sum(w * b for w, (_, b, _) in zip(p, worlds))
    approx = np.array(
        [
            (obj1 if a else 1 - obj1) * (obj2 if b else 1 - obj2) / len(offsets)
            for a, b, _ in worlds
        ]
    )
    ray_s, ray_v, event_s, event_v = [], [], [], []
    for a, b, x in worlds:
        delta = np.array([x, 0.0])
        pos = [point + delta for point in POINTS]
        ray_s.append(ray_depth(pos[0], A - START, (a, b)))
        ray_v.append(ray_depth(pos[1], B - VIEW, (a, b)))
        event_s.append(contact(pos[0], pos[5], (a, b)))
        event_v.append(
            contact(pos[1], pos[2], (a, b)) or contact(pos[2], pos[5], (a, b))
        )
        assert all(
            not contact(pos[i], pos[j], (a, b))
            for i, j in [(0, 1), (1, 3), (3, 4), (4, 5)]
        )
    l_s, l_v = law[:, ray_s], law[:, ray_v]
    es, ev = np.array(event_s), np.array(event_v)
    # A row is a first return, a column the sensor result that *would* be
    # obtained at V. Marginalizing unused columns makes policies comparable.
    truth = (l_s * p) @ l_v.T
    assert abs(truth.sum() - 1) < 1.0e-13
    first_contact = (l_s * (p * es)) @ l_v.T
    later_contact = (l_s * (p * ev)) @ l_v.T

    def policy(mass):
        at_s = l_s * mass
        rs = at_s @ es / at_s.sum(axis=1)
        rv_prior = at_s @ ev / at_s.sum(axis=1)
        rs_allowed = rs <= THRESHOLD
        initial = np.array(
            [
                shortest_first(0, {0: ok, 1: v <= THRESHOLD}) == 5
                for ok, v in zip(rs_allowed, rv_prior)
            ]
        )
        den = at_s @ l_v.T
        rv = (at_s * ev) @ l_v.T / den
        at_view = rv <= THRESHOLD
        for flag in (False, True):
            assert (shortest_first(1, {0: False, 1: flag}) == 2) == flag
        assert np.array_equal(initial, rs_allowed)
        direct = np.broadcast_to(initial[:, None], truth.shape)
        peek_and_go = (~direct) & at_view
        detour = (~direct) & (~at_view)
        probs = dict(
            direct=float(truth[direct].sum()),
            view=float(truth[~direct].sum()),
            detour=float(truth[detour].sum()),
            contact=float(
                first_contact[direct].sum() + later_contact[peek_and_go].sum()
            ),
        )
        assert abs(probs["direct"] + probs["view"] - 1) < 1.0e-13
        # A second integration conditions on *each world* before summing reports.
        crosscheck = 0.0
        for i, world_mass in enumerate(p):
            measure = l_s[:, i, None] * l_v[None, :, i]
            crosscheck += world_mass * (
                es[i] * measure[direct].sum() + ev[i] * measure[peek_and_go].sum()
            )
        assert abs(probs["contact"] - crosscheck) < 1.0e-13
        return direct, peek_and_go, probs

    # Policy cost charges the complete selected geometric route once, even if a
    # contact would terminate execution. Contact probability is reported separately.
    def length(nodes):
        return sum(
            np.linalg.norm(POINTS[b] - POINTS[a]) for a, b in zip(nodes, nodes[1:])
        )

    direct_len, side_len, detour_len = map(
        length, ([0, 5], [0, 1, 2, 5], [0, 1, 3, 4, 5])
    )
    d0, v0, out0 = policy(p)
    d1, v1, out1 = policy(approx)
    for out in (out0, out1):
        out["selected_route_length"] = (
            out["direct"] * direct_len
            + (out["view"] - out["detour"]) * side_len
            + out["detour"] * detour_len
        )
    # The first decision uses only the first beam, so its signature groups need
    # only that beam. Repeating this test with an entire two-beam signature would
    # impose a larger family of admissible weights.
    groups = np.unique(ray_s, return_inverse=True)[1]
    tr, th = cutoffs(groups, p, approx, es)
    score = (l_s * (approx * es)).sum(axis=1) / (l_s * approx).sum(axis=1)
    first_pass = ((score < THRESHOLD - GUARD) & (score < tr - GUARD)) | (
        (score > THRESHOLD + GUARD) & (score > th + GUARD)
    )
    assert not np.any((d0[:, 0] != d1[:, 0]) & first_pass)
    first_cover = float(truth[first_pass].sum())
    diff = float(truth[d0 != d1].sum())
    return dict(
        pose=u,
        association=association,
        history=use_history,
        history_bin=history_bin,
        history_probability=hist_probability,
        initial_disagreement=diff,
        first_hull_pass=first_cover,
        second_disagreement_common=float(truth[(~d0) & (~d1) & (v0 != v1)].sum()),
        joint=out0,
        product=out1,
    )


def run(output):
    results = [simulator(u, a) for u in (0.0, 0.15, 0.40) for a in (-0.8, 0.0, 0.8)]
    controls = [simulator(u, 0.0, False) for u in (0.0, 0.15, 0.40)]
    assert all(
        row["initial_disagreement"] == row["second_disagreement_common"] == 0
        for row in controls
    )
    # Integrate the selected geometry over all historical returns as a sensitivity
    # check on using a single, deliberately ambiguous historical observation.
    integrations = []
    for u in (0.0, 0.40):
        by_history = [simulator(u, 0.0, True, h) for h in range(121)]
        weights = np.array([r["history_probability"] for r in by_history])
        assert abs(weights.sum() - 1) < 1.0e-13
        summary = {
            name: float(weights @ [r[name] for r in by_history])
            for name in (
                "initial_disagreement",
                "second_disagreement_common",
                "first_hull_pass",
            )
        }
        for reader in ("joint", "product"):
            summary[reader] = {
                name: float(weights @ [r[reader][name] for r in by_history])
                for name in by_history[0][reader]
            }
        integrations.append(dict(pose=u, **summary))
    output.write_text(
        json.dumps(
            dict(settings=results, controls=controls, all_history=integrations),
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
