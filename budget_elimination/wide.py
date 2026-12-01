"""Projection analysis on the largest encoded all-candidate road window."""

from argparse import ArgumentParser
from fractions import Fraction as F
from functools import reduce
import json
from math import gcd, prod
from pathlib import Path
import time

import numpy as np

from engine import components, HIST, LAW, P, receive
from budget import read, write


def partition(profiles, bg, observed, prior, laws):
    """Eliminate each observed first-return coordinate at its last active object."""
    active = (profiles != bg).any(axis=1)
    useful = active.any(axis=0)
    live = np.flatnonzero(useful).tolist()
    last = {j: int(np.flatnonzero(active[:, j])[-1]) for j in live}
    states = {bytes(bg[live]): 1}
    peak = 1
    for i, weights in enumerate(prior):
        closing = [(k, j) for k, j in enumerate(live) if last[j] == i]
        keep = [k for k, j in enumerate(live) if last[j] != i]
        templates = [
            (bytes(profiles[i, m, live]), w) for m, w in enumerate(weights) if w
        ]
        run = {}
        for old, mass in states.items():
            for template, w in templates:
                new = bytes(map(min, old, template))
                mod = prod(laws[j][observed[j]][new[k]] for k, j in closing)
                key = bytes(new[k] for k in keep)
                run[key] = run.get(key, 0) + mass * w * mod
        states = run
        peak = max(len(states), peak)
        live = [live[k] for k in keep]
    # Discarded constant observations common to all worlds cancel at normalization.
    assert not live
    return states.get(b"", 0), peak


def one_hot(weights, i, m):
    return [
        tuple(v if k == m else 0 for k, v in enumerate(w)) if j == i else w
        for j, w in enumerate(weights)
    ]


def main(root, out):
    files = sorted((root / "all_candidate").glob("*/*/all.meta"))
    feasible = [p for p in files if read(p)["status"] == "ok"]
    original = lambda p: read(p.parent / "run.json")["n"]
    maximum = max(map(original, feasible))
    folder = next(p.parent for p in feasible if original(p) == maximum)
    inputfile = folder / "input.npz"
    with np.load(inputfile) as data:
        d, h, b, obs = (data[k] for k in ("d", "h", "b", "obs"))
    arr = read(root / "all_candidate_arrivals" / folder.parent.name / (folder.name + ".json"))
    arrivals = list(zip(arr["indices"], arr["bins"]))
    n = len(d)
    m = len(obs)
    groups = components(d[:, :, :m], b[:m])
    weights = [None] * n
    peak = 1
    start = time.perf_counter()
    for group in groups:
        local = d[group, :, :m]
        priors = [P] * len(group)
        if not np.any(local != b[:m]):
            for i in group:
                weights[i] = P
            continue
        Z, _ = partition(local, b[:m], obs, priors, [HIST] * m)
        for pos, i in enumerate(group):
            marginal = []
            for mode in range(6):
                value, width = partition(
                    local, b[:m], obs, one_hot(priors, pos, mode), [HIST] * m
                )
                peak = max(peak, width)
                marginal.append(value)
            assert sum(marginal) == Z
            scale = reduce(gcd, marginal)
            weights[i] = [v // scale for v in marginal]
    prep = time.perf_counter() - start
    begin = time.perf_counter()
    joint_read = receive((folder / "all.bin").read_bytes(), arrivals)
    assert joint_read == read(folder / "decoded.json")["all"]
    read_time = time.perf_counter() - begin
    # The projected reader receives exact object marginals and uses full future joint Bayes.
    future = d[:, :, m:]
    results = []
    begin = time.perf_counter()
    for t in range(len(arrivals) + 1):
        js = [j for j, z in arrivals[:t]]
        zs = [z for j, z in arrivals[:t]]
        layout = future[:, :, js]
        bg = b[m:][js]
        perq = [F(1)] * 9
        for group in components(layout, bg):
            loc = layout[group]
            ws = [weights[i] for i in group]
            norm, _ = partition(loc, bg, zs, ws, [LAW] * t)
            for q in range(9):
                if not h[group, :, q].any():
                    continue
                clear = [
                    [w if not hit else 0 for w, hit in zip(pr, h[i, :, q])]
                    for i, pr in zip(group, ws)
                ]
                numerator, _ = partition(loc, bg, zs, clear, [LAW] * t)
                perq[q] *= F(numerator, norm)
        risks = [1 - c for c in perq]
        gates = [r <= F(1, 10) for r in risks]
        results.append(
            dict(
                prefix=t,
                joint=joint_read[t]["risks"],
                projected=list(map(float, risks)),
                joint_gate=joint_read[t]["gate"],
                projected_gate=gates,
            )
        )
    proj_time = time.perf_counter() - begin
    exposed = (future < b[m:]).any(axis=(1, 2)) | h.any(axis=(1, 2))
    sizes = [
        sum(bool(exposed[i]) for i in g) for g in groups if any(exposed[i] for i in g)
    ]
    info = read(folder / "all.meta")
    summary = dict(
        window=folder.name,
        cohort=folder.parent.name,
        candidates=n,
        available_successes=len(feasible),
        attempts=len(files),
        history_rays=m,
        menu=len(b) - m,
        received=len(arrivals),
        historical_component_sizes=[len(g) for g in groups],
        exposed_component_sizes=sizes,
        exposed_dense_entries=sum(6**k for k in sizes),
        union_exposed=int(sum(exposed)),
        exposed_one_table_entries=6 ** int(sum(exposed)),
        full_packet_bytes=info["bytes"],
        writer_build_ms=info["ms"],
        writer_peak_width=max(max(g["widths"]) for g in info["components"]),
        decoded_matches_reference=True,
        local_redecode_seconds=read_time,
        marginal_prep_seconds=prep,
        projection_decode_seconds=proj_time,
        marginal_history_peak_states=peak,
        handoff_gate_disagreements=sum(
            a != b
            for a, b in zip(results[0]["joint_gate"], results[0]["projected_gate"])
        ),
        received_gate_disagreements=sum(
            a != b
            for r in results[1:]
            for a, b in zip(r["joint_gate"], r["projected_gate"])
        ),
        maximum_abs_risk_difference=max(
            abs(a - b) for r in results[1:] for a, b in zip(r["joint"], r["projected"])
        ),
    )
    write(out / "wide.json", dict(summary=summary, prefixes=results))
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Extracted budget_elimination data directory")
    parser.add_argument("output", type=Path, help="Output directory")
    args = parser.parse_args()
    main(args.data, args.output)
