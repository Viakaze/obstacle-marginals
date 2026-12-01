"""Cross-reader point-time replay with a projection after every return or only at handoff."""

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from sensor import kernel

TAU = 0.1
PRIOR = np.array([0.1, 0.4, 0.1, 0.1, 0.15, 0.15])


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n")


def product_of(p, world):
    q = np.ones(len(p))
    for w in world.T:
        q *= np.bincount(w, weights=p, minlength=6)[w]
    return q / q.sum()


def update(p, like):
    out = p * like
    return out / out.sum()


def run(cohort, out):
    clocks = read(cohort / "point_times.json")
    labels = {r["id"]: np.array(r["labels"], bool) for r in read(cohort / "box_labels.json")}
    windows = []
    for name, sc, eps in [("calibrated", 1.0, 0.20), ("nominal", 1.5, 0.25)]:
        K = kernel(sc, eps)
        records = []
        for wid, clock in sorted(clocks.items()):
            path = cohort / "geometry" / wid / "model.npz"
            with np.load(path) as d:
                world, ev = d["world"], d["ev"]
                p = np.prod(PRIOR[world], axis=1)
                r = p.copy()
                for z, depth in zip(d["prefix_obs"], d["prefix_bins"].T):
                    p = update(p, K[z, depth])
                    r = product_of(update(r, K[z, depth]), world)
                a = product_of(p, world)
                if name == "nominal":
                    assert (
                        np.max(np.abs(r - d["adf"])) < 1e-12
                        and np.max(np.abs(p - d["posterior"])) < 1e-12
                    )
                history = [np.array([p @ ev, a @ ev, r @ ev])]
                for i in clock["order"]:
                    z, j = clock["bins"][i], clock["slots"][i]
                    l = K[z, d["bins"][:, j]]
                    p, a, r = update(p, l), update(a, l), product_of(update(r, l), world)
                    history.append(np.array([p @ ev, a @ ev, r @ ev]))
            risks = np.stack(history)
            gates = risks <= TAU
            lab = labels[wid]
            results = {}
            for k, key in enumerate(("joint", "once", "repeated")):
                g = gates[:, k]
                diff = g != gates[:, 0]
                candidates = (4, 5, 3)
                routes = [next((i for i in candidates if step[i]), -1) for step in g]
                jroutes = [next((i for i in candidates if step[i]), -1) for step in gates[:, 0]]
                eligible = ~diff[0]
                results[key] = dict(
                    handoff=int(sum(diff[0])),
                    post=int(np.sum(diff[1:])),
                    post_eligible=int((diff[1:] & eligible).sum()),
                    eligible_prefixes=int(len(clock["order"]) * sum(eligible)),
                    new_sweeps=int(np.sum(diff[1:].any(axis=0) & eligible)),
                    terminal=int(sum(diff[-1])),
                    post_release_joint_hold=int((g[1:] & ~gates[1:, 0]).sum()),
                    post_hold_joint_release=int((~g[1:] & gates[1:, 0]).sum()),
                    terminal_route=int(routes[-1] != jroutes[-1]),
                    post_route=sum(i != j for i, j in zip(routes[1:], jroutes[1:])),
                    occupied_release=int((g[-1] & lab).sum()),
                    empty_hold=int((~g[-1] & ~lab).sum()),
                    brier_total=float(np.square(risks[-1, k] - lab).sum()),
                )
            records.append(
                dict(
                    window=wid,
                    post_prefixes=9 * len(clock["order"]),
                    arrivals=len(clock["order"]),
                    occupied=int(sum(lab)),
                    readers=results,
                )
            )
        summary = {}
        for reader in ("joint", "once", "repeated"):
            total = Counter()
            for w in records:
                total.update(w["readers"][reader])
            total["incident_logs"] = len(
                {w["window"].split("_")[0] for w in records if w["readers"][reader]["post"]}
            )
            summary[reader] = dict(total)
        windows.append(
            dict(
                kernel=name,
                threshold=TAU,
                windows=records,
                totals=summary,
                denominator=sum(w["post_prefixes"] for w in records),
                occupied=sum(w["occupied"] for w in records),
            )
        )
    save(out / "readers.json", windows)
    for w in windows:
        print(w["kernel"], w["totals"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cohort", type=Path, help="Cohort directory")
    p.add_argument("output", type=Path, help="Output directory")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    run(args.cohort, args.output)
