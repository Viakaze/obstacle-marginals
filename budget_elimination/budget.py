"""Single-query information budget, geometric connectivity, and depth-order analysis."""

import argparse
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations
import json
from math import prod
from pathlib import Path

import numpy as np

TAU = F(1, 10)


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def footprint(scopes):
    edges = defaultdict(set)
    for scope in scopes:
        for i, j in combinations(scope, 2):
            edges[i].add(j)
            edges[j].add(i)
    return edges


def order_audit(world, hist):
    """Strict order on distinct rays with the same pair of persistent object modes."""
    objects = world.shape[1]
    bg = hist[0]
    isolated = np.array(
        [
            [hist[6 ** (objects - 1 - i) * m] for m in range(1, 6)]
            for i in range(objects)
        ]
    )
    check = np.broadcast_to(bg, hist.shape).copy()
    for i, profiles in enumerate(isolated):
        check = np.minimum(check, np.vstack([bg, profiles])[world[:, i]])
    assert np.array_equal(check, hist)
    result = []
    for i, j in combinations(range(objects), 2):
        a, b = isolated[i][:, None, :], isolated[j][None, :, :]
        shared = (a < bg) & (b < bg)
        abin = ((a < b) & shared).any(axis=2)
        bbin = ((a > b) & shared).any(axis=2)
        equal = ((a == b) & shared).any(axis=2)
        names = dict(shared=shared.any(axis=2), reversed=abin & bbin, tie=equal)
        result.append(
            dict(
                i=i,
                j=j,
                **{key: bool(v.any()) for key, v in names.items()},
                **{"nominal_" + key: bool(v[0, 0]) for key, v in names.items()},
            )
        )
    return result


def check_pair(d, mass, unary, edges, higher, row, h, future, forest, sharp):
    q, j, actual = (row[k] for k in ("q", "slot", "actual_bin"))
    n = d["world"].shape[1]
    (a,), depths = forest.local_table(d["bins"][:, j], n)
    (bobj,), hit = forest.local_table(d["ev"][:, q], n)
    connected, exposure = forest.forest_table(a, bobj, unary, edges, higher)
    assert connected
    direct = np.zeros((6, 6), dtype=object)
    np.add.at(direct, (d["world"][:, a], d["world"][:, bobj]), mass)
    assert np.array_equal(forest.primitive(direct), exposure)
    # Encode and reconstruct the free 5 x 5 block given both endpoint marginals.
    wa, wb = exposure.sum(axis=1), exposure.sum(axis=0)
    rebuilt = np.zeros_like(exposure)
    rebuilt[:-1, :-1] = exposure[:-1, :-1]
    rebuilt[:-1, -1] = wa[:-1] - rebuilt[:-1, :-1].sum(axis=1)
    rebuilt[-1, :] = wb - rebuilt[:-1, :].sum(axis=0)
    assert np.array_equal(exposure, rebuilt)
    joint = list(map(int, rebuilt @ hit))
    w = list(map(int, wa))
    total = sum(w)
    b = F(sum(joint), total)
    t = [F(x, y) for x, y in zip(joint, w)]
    t5 = t[:-1] + [(b * total - sum(x * y for x, y in zip(w[:-1], t[:-1]))) / w[-1]]
    assert t == t5
    osc = max(t) - min(t)
    assert osc <= h
    sig = defaultdict(lambda: [0, 0])
    for depth, weight, event in zip(depths, w, joint):
        sig[int(depth)][0] += weight
        sig[int(depth)][1] += event
    last = max(sig)
    sig[last][1] = b * total - sum(hits for k, (_, hits) in sig.items() if k != last)
    keys = ["free", "H_tv", "H_plus", "osc_tv", "osc_plus", "exact"]
    counts = Counter()
    obs = {}
    for z, col in enumerate(future):
        likes = [int(col[k]) for k in depths]
        den = sum(x * y for x, y in zip(w, likes))
        risk = F(sum(x * y * ti for x, y, ti in zip(w, likes, t5)), den)
        sig_risk = F(
            sum(col[k] * m[1] for k, m in sig.items()),
            sum(col[k] * m[0] for k, m in sig.items()),
        )
        # Verify exposure, reduced conditional vector and future-signature representations.
        assert risk == sig_risk == F(sum(x * y for x, y in zip(joint, likes)), den)
        tv = F(sum(x * abs(y * total - den) for x, y in zip(w, likes)), 2 * total * den)

        def stable(low, high):
            assert low <= risk <= high
            return high <= TAU if b <= TAU else low > TAU

        yes = {"exact": (risk <= TAU) == (b <= TAU)}
        for name, amp in [("H", h), ("osc", osc)]:
            yes[name + "_tv"] = stable(b - amp * tv, b + amp * tv)
            yes[name + "_plus"] = stable(*sharp(w, likes, b, amp))
        yes["free"] = stable(*sharp(w, likes, b, 1))
        assert all(not v or yes["exact"] for v in yes.values())
        counts.update(yes)
        if z == actual:
            obs = yes
    assert (
        row["by_bin"]["joint_bound"] == counts["H_plus"]
        and row["by_bin"]["marginal"] == counts["free"]
    )
    assert row["by_bin"]["crosses"] == 121 - counts["exact"]
    return dict(
        window=row["window"],
        q=q,
        slot=j,
        signature_fields=len(sig) - 1,
        osc=float(osc),
        H=float(h),
        counts={k: counts[k] for k in keys},
        observed=obs,
    )


def examples(forest):
    hist, future = forest.kernels()

    def calc(w, t, menu, h):
        b = sum(x * y for x, y in zip(w, t)) / sum(w)
        osc = max(t) - min(t)
        exact, upper = [], []
        for l in menu:
            nu = [F(x * y, sum(i * j for i, j in zip(w, l))) for x, y in zip(w, l)]
            tv = sum(abs(i - F(x, sum(w))) for i, x in zip(nu, w)) / 2
            exact.append(sum(x * y for x, y in zip(nu, t)))
            upper.append(b + osc * tv)
        return dict(
            osc=float(osc),
            H=float(h),
            ratio=float(h / osc),
            exact_max=float(max(exact)),
            tv_upper_max=float(max(upper)),
            tv_release=sum(v <= TAU for v in upper),
            bins=len(menu),
        )

    # The observed historical factor and B's prior odds give P(B|A=i) directly.
    past = [(38, 35), (33, 33), (36, 35)]
    t = [F(hist[43, y], 49 * hist[43, x] + hist[43, y]) for x, y in past]
    road = calc(
        [1, 34, 13], t, [[v[d] for d in (39, 34, 37)] for v in future], F(291, 1000)
    )
    # History reads 1: depths (8,4),(2,2),(6,4) for absent/present B.
    t = [F(1, 24), F(1, 24), F(1, 93)]
    tri = calc([10, 3, 1], t, [(1, 2, 4), (4, 3, 1)], F(1, 3))
    return dict(road=road, three=tri)


def main(root, out):
    cohort = root / "retrospective_cohort"
    import forest_model as forest
    import attenuate
    from sharp import sharp_interval

    hist, future = forest.kernels()
    pool = cohort / "pairs.json"
    by_win = defaultdict(list)
    for row in read(pool):
        if row["kind"] == "single":
            by_win[row["window"]].append(row)
    audits, origins, orders = [], [], []
    for file in sorted((cohort / "geometry").glob("*/model.npz")):
        win = file.parent.name
        with np.load(file) as data:
            d = {
                k: data[k]
                for k in (
                    "world",
                    "prefix_bins",
                    "prefix_obs",
                    "ev",
                    "bins",
                    "posterior",
                )
            }
        n = d["world"].shape[1]
        orders.extend(
            dict(window=win, **r) for r in order_audit(d["world"], d["prefix_bins"])
        )
        if not by_win[win]:
            continue
        mass, unary, edges, higher, _ = forest.history_model(d, hist)
        raw = footprint([forest.local_table(v, n)[0] for v in d["prefix_bins"].T])
        observed = footprint(
            [
                forest.local_table(hist[z, v], n)[0]
                for z, v in zip(d["prefix_obs"], d["prefix_bins"].T)
            ]
        )
        coeff = {key: attenuate.pair_coeff(val) for key, val in edges.items()}
        for row in by_win[win]:
            (a,), _ = forest.local_table(d["bins"][:, row["slot"]], n)
            (b,), _ = forest.local_table(d["ev"][:, row["q"]], n)
            if row["connected"]:
                path = attenuate.path(a, b, edges)
                assert path
                audits.append(
                    check_pair(
                        d,
                        mass,
                        unary,
                        edges,
                        higher,
                        row,
                        prod(coeff[e] for e in path),
                        future,
                        forest,
                        sharp_interval,
                    )
                )
            elif row["all_bins"]["joint_bound"] and not row["all_bins"]["marginal"]:
                assert attenuate.path(a, b, edges) is None
                tag = "separate_before_reading"
                if b in forest.component(a, raw):
                    tag = (
                        "observed_scope_loss"
                        if b not in forest.component(a, observed)
                        else "rank_one_product"
                    )
                origins.append(
                    dict(
                        window=win,
                        q=row["q"],
                        slot=row["slot"],
                        probe=a,
                        blocker=b,
                        source=tag,
                    )
                )
    assert len(audits) == 124 and len(origins) == 35
    totals = {
        m: dict(
            bins=sum(r["counts"][m] for r in audits),
            menus=sum(r["counts"][m] == 121 for r in audits),
            measured=sum(r["observed"][m] for r in audits),
        )
        for m in audits[0]["counts"]
    }
    order_summ = {}
    for k in (
        "shared",
        "reversed",
        "tie",
        "nominal_shared",
        "nominal_reversed",
        "nominal_tie",
    ):
        rows = [r for r in orders if r[k]]
        order_summ[k] = dict(
            pair_windows=len(rows),
            windows=len({r["window"] for r in rows}),
            logs=len({r["window"].split("_")[0] for r in rows}),
        )
    out.mkdir(parents=True, exist_ok=False)
    for name, item in [
        ("geometric_sources", origins),
        ("road_pairs", audits),
        ("order_pairs", orders),
    ]:
        write(out / (name + ".json"), item)
    summary = dict(
        road=totals,
        sig_fields=Counter(r["signature_fields"] for r in audits),
        origin=Counter(r["source"] for r in origins),
        all_pair_windows=len(orders),
        order=order_summ,
        examples=examples(forest),
    )
    write(out / "summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Extracted budget_elimination data directory")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    main(args.data, args.output)
