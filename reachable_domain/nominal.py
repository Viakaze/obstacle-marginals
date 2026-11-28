"""Build the finite-menu benchmark from road worlds and compute exact release contracts."""

from fractions import Fraction as F
import json
import statistics
from time import perf_counter

import numpy as np
from reachable import integers, tables, left_cut, compile_depth

INCIDENT = "f3cc42c7-84a8-35c5-8683-13878bb9beeb_124_04"


def save(path, obj):
    path.write_text(json.dumps(obj, sort_keys=True, indent=1) + "\n")


def law(path):
    data = np.frombuffer(path.read_bytes(), dtype="<f8").reshape(121, 121)
    raw, den = integers(data.ravel())
    rows = [raw[j * 121 : (j + 1) * 121] for j in range(121)]
    change = 0
    for d in range(121):
        delta = den - sum(r[d] for r in rows)
        rows[d][d] += delta
        change = max(change, abs(delta))
    assert min(min(r) for r in rows) > 0
    return rows, F(change, den)


def avg(groups):
    rows = [q["mass"] for g in groups for q in g["queries"]]
    return {k: float(sum((F(r[k]) for r in rows), F(0)) / len(rows)) for k in rows[0]}


def run(folder, out):
    out.mkdir()
    kernel, change = law(folder / "kernel_f64le.bin")
    coarse = [
        [sum(kernel[z][c] for z in s) for c in range(121)]
        for s in [range(40), range(40, 80), range(80, 121)]
    ]
    raw_results = []
    deep = []
    profiles = []
    selected = None
    for f in sorted(folder.glob("*.npz")):
        name = f.name
        with np.load(f) as m:
            worlds, events, bins = m["world"].tolist(), m["ev"].tolist(), m["bins"].tolist()
            joint, _ = integers(m["posterior"])
            slots = len(bins[0])
        is_forest = name.startswith("forest")
        if is_forest:
            for k in range(1, slots + 1):
                tic = perf_counter()
                keys, groups = tables(worlds, events, bins, joint, k)
                built = perf_counter()
                jmass, amass, jh, ah = zip(*groups)
                for h, c in zip(zip(*jh), zip(*ah)):
                    left_cut(jmass, amass, h, c, F(1, 10))
                end = perf_counter()
                profiles.append(
                    dict(
                        window=name,
                        k=k,
                        signatures=len(keys),
                        group_ms=1000 * (built - tic),
                        hull_ms=1000 * (end - built),
                    )
                )
            keys, groups = tables(worlds, events, bins, joint, 1)
            z = compile_depth(keys, groups, kernel, 1)
            raw_results.append(dict(window=name, **z))
        variable = (
            slots >= 2
            and len(set(b[0] for b in bins)) > 1
            and len(set(b[1] for b in bins)) > 1
            and any(len(set(col)) > 1 for col in zip(*events))
        )
        if is_forest and (not variable or selected is not None):
            continue
        if is_forest:
            selected = name
        for tag, k, ker in [
            ("two_full_bins", min(slots, 2), kernel),
            ("full_three_bins", slots, coarse),
        ]:
            keys, groups = tables(worlds, events, bins, joint, k)
            tic = perf_counter()
            result = compile_depth(keys, groups, ker, k)
            elapsed = perf_counter() - tic
            deep.append(
                dict(window=name, design=tag, elapsed_s=elapsed, signatures=len(keys), **result)
            )
    summary = {
        "query_mean": avg(raw_results),
        "queries": sum(len(r["queries"]) for r in raw_results),
        "sweeps_with_unsafe": sum(q["unsafe_paths"] > 0 for w in raw_results for q in w["queries"]),
        "unsafe_paths": sum(q["unsafe_paths"] for w in raw_results for q in w["queries"]),
        "sweeps_hull_gap": sum(
            F(q["mass"]["hull"]) < F(q["mass"]["halfline"])
            for w in raw_results
            for q in w["queries"]
        ),
        "sweeps_halfline_gap": sum(
            F(q["mass"]["halfline"]) < F(q["mass"]["all_intervals"])
            for w in raw_results
            for q in w["queries"]
        ),
        "sweeps_mixed_fiber": sum(
            F(q["mass"]["mixed_fiber_loss"]) > 0 for w in raw_results for q in w["queries"]
        ),
        "max_delta": str(change),
        "selected": selected,
        "profile_by_k": {},
    }
    for k in range(1, 9):
        rs = [r for r in profiles if r["k"] == k]
        summary["profile_by_k"][k] = {
            key: [min(v), statistics.median(v), max(v)]
            for key in ["signatures", "group_ms", "hull_ms"]
            if (v := [r[key] for r in rs])
        }
    save(out / "road_one_slot.json", raw_results)
    save(out / "deep.json", deep)
    save(out / "writer_times.json", profiles)
    save(out / "summary.json", summary)
    print(json.dumps(summary, indent=1))
    for x in deep:
        print(x["window"], x["design"], x["growth"], x["elapsed_s"], avg([x]))
