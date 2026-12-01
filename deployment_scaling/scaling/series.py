"""Enumerate compact independent components up to 1,296 worlds on all-candidate road inputs."""

import argparse
from fractions import Fraction as F
from functools import reduce
import json
from math import gcd, prod
from pathlib import Path
import numpy as np

P = (2, 8, 2, 2, 3, 3)
CAP = 1296


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=1, sort_keys=True, allow_nan=False) + "\n")


def groups(mask):
    remaining = [{i} for i in range(len(mask))]
    for hit in mask.T:
        scope = set(map(int, np.flatnonzero(hit)))
        if not scope:
            continue
        linked = [x for x in remaining if x & scope]
        remaining = [x for x in remaining if not x & scope] + [set.union(*linked)]
    return sorted((sorted(v) for v in remaining), key=lambda item: item[0])


def equivalents(d, h):
    classes = {}
    for i in range(6):
        key = (d[i].tobytes(), h[i].tobytes())
        if key not in classes:
            classes[key] = [i, 0]
        classes[key][1] += P[i]
    return list(classes.values())


def laws():
    g = np.arange(121)
    raw = np.exp(-abs(g[:, None] - g[None, :]) / 1.5)
    out = []
    for law in (
        0.75 * raw / raw.sum(axis=0, keepdims=True) + 0.25 / 121,
        0.75 * (raw / raw.sum(axis=0)) + 0.25 / 121,
    ):
        A = []
        for row in law:
            ratios = [float(x).as_integer_ratio() for x in row]
            highest = max(x[1] for x in ratios)
            A.append([a * (highest // b) for a, b in ratios])
        out.append(np.array(A, dtype=object))
    return out


def compact_worlds(group, d, h, bg, obs, arr, classes, K):
    sizes = [len(classes[i]) for i in group]
    coords = np.indices(sizes).reshape(len(group), -1).T
    depth = np.broadcast_to(bg, (len(coords), len(bg))).copy()
    event = np.zeros((len(coords), 9), bool)
    p = np.ones(len(coords), dtype=object)
    for i, j in enumerate(group):
        ids, weights = zip(*classes[j])
        idx = np.array(ids)[coords[:, i]]
        depth = np.minimum(depth, d[j, idx])
        event |= h[j, idx]
        p *= np.array(weights, dtype=object)[coords[:, i]]
    for z, depth_col in zip(obs, depth.T):
        l = K[0][z, depth_col]
        p *= l // reduce(gcd, l)
    a = np.ones(len(coords), dtype=object)
    for i, k in enumerate(sizes):
        marg = [sum(p[coords[:, i] == m]) for m in range(k)]
        a *= np.array(marg, dtype=object)[coords[:, i]] // reduce(gcd, marg)
    ans = []
    for t in range(len(arr) + 1):
        if t:
            j, z = arr[t - 1]
            l = K[1][z, depth[:, len(obs) + j]]
            l = l // reduce(gcd, l)
            p *= l
            a *= l
        ans.append([[F(sum(mass[~hit]), sum(mass)) for hit in event.T] for mass in (p, a)])
    return ans


def audit(root, out):
    exp = root / "all_candidate"
    arrival_dir = root / "all_candidate_arrivals"
    files = sorted(exp.glob("*/*/run.json"))
    assert len(files) == 288
    K = laws()
    rows = []
    for path in files:
        folder = path.parent
        cohort = folder.parent.name
        wid = folder.name
        run = read(path)
        arm = run["arms"]["all"]
        with np.load(folder / "input.npz") as data:
            d, h, bg, obs = [data[k] for k in ("d", "h", "b", "obs")]
        arrival = read(arrival_dir / cohort / (wid + ".json"))
        arr = list(zip(arrival["indices"], arrival["bins"]))
        n = len(d)
        pre = len(obs)
        mask = (d < bg).any(axis=1)
        joint_groups = groups(mask)
        past = groups(mask[:, :pre])
        exposed = (mask[:, pre:]).any(axis=1)
        obstacle = h.any(axis=1)
        structural = []
        for q, block in enumerate(obstacle.T):
            relevant = set(i for g in joint_groups if any(block[g]) for i in g)
            exposed_set = set(np.flatnonzero(block | exposed)) & relevant
            structural.append(all(len(set(g) & exposed_set) <= 1 for g in past))
        classes = [equivalents(x, y) for x, y in zip(d, h)]
        maxrows = max([1] + [prod(len(classes[i]) for i in g) for g in joint_groups])
        row = dict(
            id=wid,
            cohort=cohort,
            n=n,
            capped_writer_status=arm["status"],
            arrivals=len(arr),
            max_component=max([0] + [len(x) for x in joint_groups]),
            max_compact_worlds=maxrows,
            structural_sweeps=sum(structural),
            all_structural=all(structural),
            enumerated=maxrows <= CAP,
        )
        if maxrows <= CAP:
            ref = read(folder / "decoded.json").get("all") if arm["status"] == "ok" else None
            prob = [[[F(1)] * 9 for _ in range(2)] for _ in range(len(arr) + 1)]
            for g in joint_groups:
                if not obstacle[g].any():
                    continue
                tables = compact_worlds(g, d, h, bg, obs, arr, classes, K)
                for t, (P0, P1) in enumerate(tables):
                    for r, vec in enumerate((P0, P1)):
                        prob[t][r] = [x * y for x, y in zip(prob[t][r], vec)]
            disagree = []
            peakdiff = 0.0
            false_release = 0
            false_hold = 0
            route_diff = []
            for t, (joint, projection) in enumerate(prob):
                gate = [s >= F(9, 10) for s in joint]
                pr = [s >= F(9, 10) for s in projection]
                if ref:
                    assert (
                        gate == ref[t]["gate"] and [float(1 - x) for x in joint] == ref[t]["risks"]
                    )
                assert all(joint[q] == projection[q] for q in range(9) if structural[q])
                disagree.append([q for q in range(9) if gate[q] != pr[q]])
                route = lambda s: next((k for k in (4, 5, 3) if s[k]), -1)
                route_diff.append(route(gate) != route(pr))
                if t:
                    peakdiff = max(
                        peakdiff, max(float(abs(a - b)) for a, b in zip(joint, projection))
                    )
                    false_release += sum(g and not j for g, j in zip(pr, gate))
                    false_hold += sum(j and not g for g, j in zip(pr, gate))
            new = {q for row0 in disagree[1:] for q in row0 if q not in disagree[0]}
            row.update(
                handoff=len(disagree[0]),
                post=sum(map(len, disagree[1:])),
                terminal=len(disagree[-1]),
                eligible_post=sum(sum(q not in disagree[0] for q in d0) for d0 in disagree[1:]),
                eligible_prefixes=len(arr) * (9 - len(disagree[0])),
                new_sweeps=len(new),
                maxrisk=peakdiff,
                release_vs_joint_hold=false_release,
                hold_vs_joint_release=false_hold,
                terminal_route=int(route_diff[-1]),
                post_routes=sum(route_diff[1:]),
                reference_checked=ref is not None,
            )
        rows.append(row)

    def summary(selected):
        exact = [r for r in selected if r["enumerated"]]
        nume = sum(r["arrivals"] * 9 for r in exact)
        cases = {
            a: sum(r[a] for r in exact)
            for a in [
                "handoff",
                "post",
                "terminal",
                "new_sweeps",
                "eligible_post",
                "eligible_prefixes",
                "post_routes",
                "terminal_route",
                "release_vs_joint_hold",
                "hold_vs_joint_release",
                "reference_checked",
            ]
        }
        geom = sum(r["structural_sweeps"] for r in selected)
        return dict(
            windows=len(selected),
            logs=len({r["id"].split("_")[0] for r in selected}),
            capped_writer_completed=sum(r["capped_writer_status"] == "ok" for r in selected),
            structural=geom,
            all_structural_windows=sum(r["all_structural"] for r in selected),
            exact_windows=len(exact),
            exact_logs=len({r["id"].split("_")[0] for r in exact}),
            exact_n_range=[
                min((r["n"] for r in exact), default=None),
                max((r["n"] for r in exact), default=None),
            ],
            exact_prefixes=nume,
            exact_incident_windows=sum(r["post"] > 0 for r in exact),
            exact_incident_logs=len({r["id"].split("_")[0] for r in exact if r["post"]}),
            certified_or_enumerated_sweeps=sum(
                9 if r["enumerated"] else r["structural_sweeps"] for r in selected
            ),
            max_gap=max((r["maxrisk"] for r in exact), default=None),
            **cases,
        )

    metrics = {
        "all": summary(rows),
        "over_four": summary([r for r in rows if r["n"] > 4]),
        "strata": {
            s: summary([r for r in rows if a <= r["n"] <= b])
            for s, a, b in [("0-4", 0, 4), ("5-10", 5, 10), ("11-20", 11, 20), ("21-39", 21, 39)]
        },
    }
    save(out / "scale_windows.json", rows)
    save(out / "scale_summary.json", metrics)
    print(metrics["over_four"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path, help="Extracted deployment_scaling data directory")
    p.add_argument("out", type=Path, help="Output directory")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    audit(a.data, a.out)
