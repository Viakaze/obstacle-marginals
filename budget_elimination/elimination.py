"""Recover first-return factors and eliminate variable buckets on four-object road windows."""

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
import forest_model as forest


def multiply(factors):
    scope = tuple(sorted(set().union(*(axes for axes, _ in factors))))
    result = np.array(1, dtype=object)
    for axes, table in factors:
        result = result * np.asarray(table, dtype=object).reshape(
            tuple(6 if i in axes else 1 for i in scope)
        )
    return scope, result


def endpoint(factors, pair, n):
    live = factors.copy()
    remaining = set(range(n)) - set(pair)
    sizes = []
    while remaining:

        def cost(i):
            return len(set().union(*(s for s, _ in live if i in s))), i

        i = min(remaining, key=cost)
        scope, table = multiply([(s, v) for s, v in live if i in s])
        sizes.append(table.size)
        live = [(s, v) for s, v in live if i not in s]
        live.append((tuple(j for j in scope if j != i), table.sum(axis=scope.index(i))))
        remaining.remove(i)
    scope, table = multiply(live)
    assert scope == tuple(sorted(pair))
    return forest.primitive(table), max(sizes + [table.size])


def history_factors(data, kernel):
    n = data["world"].shape[1]
    factors = [((i,), forest.PRIOR.copy()) for i in range(n)]
    others = set()
    for z, depths in zip(data["prefix_obs"], data["prefix_bins"].T):
        axes, local = forest.local_table(depths, n)
        if not axes:
            continue
        bg = int(depths[0])
        partial = np.array(bg)
        for axis in axes:
            modes = depths[np.arange(6) * 6 ** (n - axis - 1)]
            partial = np.minimum(partial[..., None], modes)
        assert np.array_equal(local, partial)
        # Each deterministic depth accumulator has now been contracted.
        factors.append((axes, forest.primitive(kernel[z, partial])))
        if len(axes) > 2:
            others.add(axes)
    return factors, bool(others)


def run(root):
    history, _ = forest.kernels()
    total = Counter()
    peak = 0
    forest_pairs = {
        (r["window"], r["q"], r["slot"])
        for r in json.loads((root / "pairs.json").read_text())
        if r["kind"] == "single"
    }
    found = set()
    observed = []
    for file in sorted((root / "geometry").glob("*/model.npz")):
        name = file.parent.name
        packet = root / "arrivals" / f"{name}.json"
        slots = json.loads(packet.read_text())["indices"]
        with np.load(file) as data:
            worlds = data["world"]
            n = worlds.shape[1]
            factors, many = history_factors(data, history)
            masses, *_ = forest.history_model(data, history)
            total["windows"] += 1
            total["windows_with_higher_geometric_scope"] += many
            cached = {}
            for q, event in enumerate(data["ev"].T):
                block, _ = forest.local_table(event, n)
                if len(block) != 1:
                    continue
                for j in slots:
                    probe, _ = forest.local_table(data["bins"][:, j], n)
                    if len(probe) != 1 or probe == block:
                        continue
                    pair = tuple(sorted((probe[0], block[0])))
                    if pair not in cached:
                        computed, size = endpoint(factors, pair, n)
                        direct = np.zeros((6, 6), dtype=object)
                        np.add.at(
                            direct, (worlds[:, pair[0]], worlds[:, pair[1]]), masses
                        )
                        assert np.array_equal(computed, forest.primitive(direct))
                        cached[pair] = size
                    peak = max(peak, cached[pair])
                    found.add((name, q, j))
            observed.append(
                dict(
                    window=name,
                    pairs=len([f for f in found if f[0] == name]),
                    window_endpoint_tables=len(cached),
                )
            )
    assert forest_pairs <= found
    sweeps = lambda keys: {(w, q) for w, q, j in keys}
    return dict(
        total,
        pairs=len(found),
        sweeps=len(sweeps(found)),
        forest_pairs=len(forest_pairs),
        forest_sweeps=len(sweeps(forest_pairs)),
        largest_bucket_cells=peak,
        distinct_window_endpoints=sum(r["window_endpoint_tables"] for r in observed),
        windows_with_eligible_sweep=len({w for w, q in sweeps(found)}),
        windows_detail=observed,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", type=Path)
    print(json.dumps(run(parser.parse_args().cohort), indent=2, sort_keys=True))
