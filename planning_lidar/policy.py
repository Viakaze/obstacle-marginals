"""Exact one-look active-sensing policy on road-derived latent worlds."""

import argparse
import collections
import gzip
import json
from pathlib import Path
import numpy as np


def normalize(p):
    return p / p.sum()


def channels(p, event, bins, law):
    # Each column gives the joint chance of the reading and collision for one sweep.
    out = []
    for depth in bins.T:
        evidence = law @ np.bincount(depth, weights=p, minlength=121)
        joint = law @ np.stack(
            [np.bincount(depth, weights=p * flag, minlength=121) for flag in event.T],
            axis=1,
        )
        assert np.allclose(joint.sum(axis=0), p @ event) and np.isclose(
            evidence.sum(), 1
        )
        out.append((evidence, joint))
    return out


def evaluate_policy(p, events, candidates, reference, tau, price):
    risk = p @ events
    values = [risk, np.full(len(risk), tau)]
    masks = []
    for evidence, both in candidates:
        release = both <= tau * evidence[:, None]
        values.append(price + np.minimum(both, tau * evidence[:, None]).sum(axis=0))
        masks.append(release)
    # Deterministic common tie rule: go, bypass, then earliest numbered look.
    choices = np.argmin(np.round(np.array(values), 13), axis=0)
    pref, ref_channels = reference
    outcomes = []
    for q, choice in enumerate(choices):
        if choice == 0:
            collision, wait = pref[q], 0.0
        elif choice == 1:
            collision, wait = 0.0, 1.0
        else:
            zmask = masks[choice - 2][:, q]
            evidence, both = ref_channels[choice - 2]
            collision = both[zmask, q].sum()
            wait = evidence[~zmask].sum()
        look = float(choice >= 2)
        outcomes.append([collision, wait, look, collision + tau * wait + price * look])
    return choices, np.array(outcomes)


def run(data, prefixes, out):
    with gzip.open(prefixes, "rt") as f:
        rows = [json.loads(s) for s in f if s.strip()]
    by = collections.defaultdict(list)
    for x in rows:
        if x["order"] == "point_time":
            by[x["window"]].append(x)
    depths = np.arange(121)
    kernel = np.exp(-abs(depths[:, None] - depths[None, :]))
    law = 0.8 * kernel / kernel.sum(axis=0) + 0.2 / 121
    end = []
    bypolicy = []
    tau = 0.10
    cost = 0.005
    for wid, stream in sorted(by.items()):
        stream.sort(key=lambda x: x["t"])
        end.append(stream[-1])
        path = data / "geometry" / wid / "model.npz"
        with np.load(path) as m:
            w = m["world"]
            hbins = m["prefix_bins"]
            obs = m["prefix_obs"]
            events = m["ev"].astype(float)
            bins = m["bins"]
        p = normalize(np.prod(np.array([0.1, 0.4, 0.1, 0.1, 0.15, 0.15])[w], axis=1))
        for j, z in enumerate(obs):
            p = normalize(p * law[z, hbins[:, j]])
        a = normalize(
            np.prod([np.bincount(v, weights=p, minlength=6)[v] for v in w.T], axis=0)
        )
        context = stream[int(len(stream) > 1)]
        slots = list(range(bins.shape[1]))
        if context["t"]:
            j = context["slot"]
            likelihood = law[context["z"], bins[:, j]]
            p = normalize(p * likelihood)
            a = normalize(a * likelihood)
            slots.remove(j)
        assert np.allclose(p @ events, context["joint"], atol=1e-12) and np.allclose(
            a @ events, context["projected"], atol=1e-12
        )
        pc = channels(p, events, bins[:, slots], law)
        ac = channels(a, events, bins[:, slots], law)
        r = (p @ events, pc)
        j, jo = evaluate_policy(p, events, pc, r, tau, cost)
        k, ko = evaluate_policy(a, events, ac, r, tau, cost)
        assert (jo[:, 3] <= ko[:, 3] + 1.0e-11).all()
        for q in range(9):
            bypolicy.append(
                dict(
                    window=wid,
                    log=context["log"],
                    sweep=q,
                    j_action=int(j[q]),
                    p_action=int(k[q]),
                    slots=slots,
                    joint=jo[q].tolist(),
                    projected=ko[q].tolist(),
                )
            )
    P = np.array([e["joint"] for e in end])
    Q = np.array([e["projected"] for e in end])
    Y = np.array([e["labels"] for e in end], bool)
    metrics = {}
    for t in (0.01, 0.05, 0.1, 0.2):
        dk = {}
        for label, M in [("joint", P), ("projected", Q)]:
            G = M <= t
            dk[label] = dict(
                releases=int(G.sum()),
                occupied_release=int((G & Y).sum()),
                clear_hold=int((~G & ~Y).sum()),
            )
        dk["terminal_disagreements"] = int(np.count_nonzero((P <= t) != (Q <= t)))
        metrics[str(t)] = dk
    J = np.array([e["joint"] for e in bypolicy])
    A = np.array([e["projected"] for e in bypolicy])
    gl = np.array([e["log"] for e in end])
    distinct = np.unique(gl)
    rng = np.random.default_rng(110025)
    audit = {}
    for name, errs in [
        ("joint_label", (P - Y) ** 2),
        ("projected_label", (Q - Y) ** 2),
        ("projection", (Q - P) ** 2),
    ]:
        v = np.array([errs[gl == g].mean() for g in distinct])
        ix = rng.integers(len(v), size=(10000, len(v)))
        audit[name] = [
            float(v.mean()),
            *np.quantile(v[ix].mean(axis=1), [0.025, 0.975]).tolist(),
        ]
    summary = dict(
        logs=len(distinct),
        windows=len(by),
        sweeps=int(Y.size),
        occupied=int(Y.sum()),
        clear=int((~Y).sum()),
        terminal=metrics,
        mse=audit,
        semi_closed=dict(
            tau=tau,
            query_price=cost,
            axes=[
                "joint-model collision",
                "bypass frequency",
                "probe frequency",
                "joint-model loss",
            ],
            joint=J.mean(axis=0).tolist(),
            projected=A.mean(axis=0).tolist(),
            action_changes=sum(e["j_action"] != e["p_action"] for e in bypolicy),
            loss_changes=int((A[:, 3] > J[:, 3] + 1e-12).sum()),
            max_regret=float((A[:, 3] - J[:, 3]).max()),
            windows_with_regret=len(
                {
                    e["window"]
                    for e in bypolicy
                    if e["projected"][3] > e["joint"][3] + 1e-12
                }
            ),
        ),
    )
    out.mkdir(exist_ok=True, parents=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    with gzip.open(out / "policies.jsonl.gz", "wt") as f:
        for row in bypolicy:
            f.write(json.dumps(row) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("data", type=Path, help="Extracted planning_lidar data directory")
    a.add_argument("prefixes", type=Path, help="Path to fitted_prefixes.jsonl.gz")
    a.add_argument("out", type=Path, help="Output directory")
    run(**vars(a.parse_args()))
