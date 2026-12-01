"""All first-slot outcomes using the transferred scale .50 m and contamination .20."""

from fractions import Fraction as F
import math
import numpy as np
from reachable import primitive, tables, compile_depth
from nominal import avg, save, law


def posterior(worlds, history, z, kernel):
    prior = [2, 8, 2, 2, 3, 3]
    joint = [math.prod(prior[i] for i in w) for w in worlds]
    for j, v in enumerate(z):
        col = history[:, j].tolist()
        unique = sorted(set(col))
        factors, _ = primitive([kernel[v][s] for s in unique])
        lookup = dict(zip(unique, factors))
        joint = [m * lookup[c] for m, c in zip(joint, col)]
    weights, _ = primitive(joint)
    return weights


def run(folder, geometry_dir, out):
    out.mkdir()
    results = []
    kernel, delta = law(folder / "kernel_f64le.bin")
    for f in sorted(folder.glob("*.npz")):
        name = f.name
        with np.load(f) as h, np.load(geometry_dir / ("forest__" + name)) as m:
            worlds, ev, bins = m["world"].tolist(), m["ev"].tolist(), m["bins"].tolist()
            joint = posterior(worlds, h["bins"], h["observed"].tolist(), kernel)
        sig, groups = tables(worlds, ev, bins, joint, 1)
        results.append(dict(window=name, **compile_depth(sig, groups, kernel, 1)))
    summary = dict(queries=9 * len(results), query_mean=avg(results), max_delta=str(delta))
    for kind in ["unsafe_paths", "joint_only_paths"]:
        pairs = [
            (r["window"], i, q) for r in results for i, q in enumerate(r["queries"]) if q[kind]
        ]
        summary[kind] = dict(
            sweeps=len(pairs),
            windows=len({n for n, i, q in pairs}),
            logs=len({n.split("_")[0] for n, i, q in pairs}),
            paths=sum(q[kind] for n, i, q in pairs),
        )
    summary["hull_gap"] = sum(
        F(q["mass"]["halfline"]) > F(q["mass"]["hull"]) for r in results for q in r["queries"]
    )
    summary["halfline_gap"] = sum(
        F(q["mass"]["all_intervals"]) > F(q["mass"]["halfline"])
        for r in results
        for q in r["queries"]
    )
    summary["mixed"] = sum(
        F(q["mass"]["mixed_fiber_loss"]) > 0 for r in results for q in r["queries"]
    )
    save(out / "fitted.json", results)
    save(out / "summary.json", summary)
    print(summary)
