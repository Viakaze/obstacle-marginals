"""Paired sensitivity of the once-projected reader on road handoff tables."""

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

THRESHOLD = 0.1
GUARD = 1.0e-10
SINGLE = np.array([0.1, 0.4, 0.1, 0.1, 0.15, 0.15])


def read(path):
    return json.loads(path.read_text())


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


def norm(values):
    return values / values.sum()


def scopes(table, n):
    """Variables on which each recorded deterministic column can depend."""
    values = table.reshape((6,) * n + (-1,))
    return np.array(
        [
            np.any(np.diff(values.astype(int), axis=i), axis=tuple(range(n)))
            for i in range(n)
        ],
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


def cutoffs(group, p, approx, event):
    """Two-point intersections with y=0, evaluated in long double.

    Working ratios are homogeneous in the two checkpoint normalizations.
    """
    order = np.argsort(group, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(group[order])) + 1]
    p, approx = p[order].astype(np.longdouble), approx[order].astype(np.longdouble)
    event = event[order].astype(np.longdouble)
    aq = np.add.reduceat(approx, starts)
    x = np.add.reduceat(approx * event, starts) / aq
    y = np.add.reduceat(p * (10 * event - 1), starts) / aq
    nonneg, nonpos = y >= 0, y <= 0
    low = np.min(x[nonneg], initial=np.inf)
    high = np.max(x[nonpos], initial=-np.inf)
    plus, minus = y > 0, y < 0
    if plus.any() and minus.any():
        pos, neg = y[plus, None], -y[None, minus]
        fraction = neg / (pos + neg)
        crosses = fraction * x[plus, None] + (1 - fraction) * x[None, minus]
        low = min(low, crosses.min())
        high = max(high, crosses.max())
    return low, high


def run_case(
    data, clock, labels, cap, slot_cap, law, history_law, baseline_reference=None
):
    all_worlds = data["world"]
    n = min(cap, all_worlds.shape[1])
    keep = np.all(all_worlds[:, n:] == 0, axis=1)
    world = all_worlds[keep, :n]
    event = data["ev"][keep]
    history = data["prefix_bins"][keep]
    obs = data["prefix_obs"]
    full_menu = data["bins"].shape[1]
    subset = np.linspace(0, full_menu - 1, min(full_menu, slot_cap), dtype=int)
    future = data["bins"][np.ix_(keep, subset)]
    remap = {slot: i for i, slot in enumerate(subset)}
    stream = [
        (remap[clock["slots"][i]], clock["bins"][i])
        for i in clock["order"]
        if clock["slots"][i] in remap
    ]
    p = np.prod(SINGLE[world], axis=1)
    for j, z in enumerate(obs):
        p = norm(p * history_law[z, history[:, j]])
    approx = np.ones(len(p))
    for i in range(n):
        marginal = np.bincount(world[:, i], weights=p, minlength=6)
        approx *= marginal[world[:, i]]
    approx = norm(approx)
    if baseline_reference is not None:
        assert np.max(abs(p - data["posterior"])) < 1.0e-12
        assert np.max(abs(p @ event - baseline_reference[0])) < 1.0e-12
    groups = np.unique(future, axis=0, return_inverse=True)[1].reshape(-1)
    hist_scope = scopes(history, n)
    fut_scope = scopes(future, n)
    event_scope = scopes(event, n)
    structural = np.array(
        [exposure(hist_scope, fut_scope, col) for col in event_scope.T]
    )
    limits = [
        (-np.inf, np.inf) if structural[q] else cutoffs(groups, p, approx, col)
        for q, col in enumerate(event.T)
    ]
    tr, th = np.asarray(limits).T
    initial = (p @ event <= THRESHOLD) == (approx @ event <= THRESHOLD)
    changes = np.zeros(9, dtype=bool)
    c = Counter(
        windows=1,
        candidate_count=n,
        arrivals=len(stream),
        handoff_differences=int((~initial).sum()),
        sweeps=9,
        eligible_sweeps=int(initial.sum()) * bool(stream),
    )
    incidents = []
    for t, (j, z) in enumerate(stream, 1):
        p = norm(p * law[z, future[:, j]])
        approx = norm(approx * law[z, future[:, j]])
        r, s = p @ event, approx @ event
        jr, ar = r <= THRESHOLD, s <= THRESHOLD
        routes = [next((k for k in (4, 5, 3) if gate[k]), -1) for gate in (jr, ar)]
        c["route_prefixes"] += 1
        c["differing_route_prefixes"] += int(routes[0] != routes[1])
        if t == len(stream):
            c["differing_terminal_routes"] = int(routes[0] != routes[1])
            for k, name in zip(routes, ("joint", "product")):
                c[name + "_terminal_route_occupied"] = int(k >= 0 and labels[k])
        gap = np.minimum(abs(r - THRESHOLD), abs(s - THRESHOLD))
        c["near_threshold"] += int((gap < GUARD).sum())
        differs = (jr != ar) & initial
        changes |= differs
        passes = (
            structural
            | ((s < THRESHOLD - GUARD) & (s < tr - GUARD))
            | ((s > THRESHOLD + GUARD) & (s > th + GUARD))
        )
        assert not np.any(passes & differs)
        assert np.max(abs(r[structural] - s[structural]), initial=0) < GUARD
        c.update(
            prefixes=int(initial.sum()),
            confirmed=int((passes & initial).sum()),
            structural=int((structural & initial).sum()),
            disagreement=int(differs.sum()),
            projected_release=int((differs & ar).sum()),
            joint_release=int((differs & jr).sum()),
        )
        for q in np.flatnonzero(differs):
            incidents.append([t, int(q), float(r[q]), float(s[q]), bool(labels[q])])
    c["incident_sweeps"] = int(changes.sum())
    c["incident_windows"] = int(changes.any())
    if baseline_reference is not None:
        assert np.max(abs(p @ event - baseline_reference[-1])) < 1.0e-12
    return c, incidents


def run(cohort, destination):
    clock_path = cohort / "point_times.json"
    label_path = cohort / "box_labels.json"
    times = read(clock_path)
    labels = {r["id"]: r["labels"] for r in read(label_path)}
    arms = [(e, b, 4, 8) for e in (0.25, 0.10, 0.01) for b in (0.25, 0.75, 1.50)]
    arms += [(0.25, 0.75, 4, m) for m in (2, 4)] + [(0.25, 0.75, n, 8) for n in (2, 3)]
    laws = {(e, b): kernel(e, b) for e, b, _, _ in arms}
    history_laws = {(e, b): kernel(e, b, True) for e, b, _, _ in arms}
    rows, events = [], []
    for wid in sorted(times):
        model = cohort / "geometry" / wid / "model.npz"
        predictions = cohort / "predictions" / (wid + ".json")
        reference = np.array(read(predictions)["joint"])
        with np.load(model) as bundle:
            data = dict(bundle)
        for e, b, n, m in arms:
            base = (e, b, n, m) == (0.25, 0.75, 4, 8)
            counts, incidents = run_case(
                data,
                times[wid],
                labels[wid],
                n,
                m,
                laws[e, b],
                history_laws[e, b],
                reference if base else None,
            )
            rows.append(dict(e=e, b=b, cap=n, menu=m, id=wid, **counts))
            events.extend(
                [
                    dict(
                        e=e,
                        b=b,
                        cap=n,
                        menu=m,
                        id=wid,
                        prefix=t,
                        q=q,
                        joint=r,
                        product=s,
                        occupied=occ,
                    )
                    for t, q, r, s, occ in incidents
                ]
            )
    summary = []
    for e, b, n, m in arms:
        sub = [r for r in rows if (r["e"], r["b"], r["cap"], r["menu"]) == (e, b, n, m)]
        totals = Counter()
        for row in sub:
            totals.update(
                {
                    k: v
                    for k, v in row.items()
                    if k not in ("id", "e", "b", "cap", "menu")
                }
            )
        logs = {r["id"].split("_")[0] for r in sub if r["incident_windows"]}
        odds = np.max(laws[e, b] / np.min(laws[e, b], axis=1, keepdims=True))
        summary.append(
            dict(
                e=e,
                b=b,
                cap=n,
                menu=m,
                incident_logs=len(logs),
                kernel_max_ratio=float(odds),
                **totals,
            )
        )
    assert len(times) == 96 and len({k.split("_")[0] for k in times}) == 32
    base = next(
        r
        for r in summary
        if (r["e"], r["b"], r["cap"], r["menu"]) == (0.25, 0.75, 4, 8)
    )
    assert (base["prefixes"], base["disagreement"]) == (6795, 0)
    for name, value in [
        ("road_summary", summary),
        ("road_windows", rows),
        ("road_events", events),
    ]:
        (destination / (name + ".json")).write_text(json.dumps(value, indent=1) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cohort", type=Path, help="Cohort directory")
    ap.add_argument("destination", type=Path, help="Output directory")
    args = ap.parse_args()
    args.destination.mkdir(parents=True, exist_ok=True)
    run(args.cohort, args.destination)
