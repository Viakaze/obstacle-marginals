"""Clustered scores and denominators for the four range models."""

import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path

import numpy as np

from evaluate import CONFIG, TAUS, write


def summarize(rows, tau_index):
    tau = TAUS[tau_index]
    base = {r["window"]: r for r in rows if r["t"] == 0}
    arrived = [r for r in rows if r["t"] > 0]
    jr = np.asarray([r["joint"] for r in arrived])
    pr = np.asarray([r["projected"] for r in arrived])
    release, projected_release = jr <= tau, pr <= tau
    flags = release != projected_release
    occ = np.asarray([r["labels"] for r in arrived])
    structural = np.asarray([r["structural"] for r in arrived])
    mask = np.array([r["pass_masks"][tau_index] for r in arrived])
    passed = ((mask[:, None] >> np.arange(9)) & 1).astype(bool)
    assert not np.any(passed & flags)
    eligible = np.array(
        [
            (np.array(base[r["window"]]["joint"]) <= tau)
            == (np.array(base[r["window"]]["projected"]) <= tau)
            for r in arrived
        ]
    )
    windows, logs, sweeps = set(), set(), set()
    for i, q in zip(*np.nonzero(flags)):
        r = arrived[i]
        windows.add(r["window"])
        logs.add(r["log"])
        sweeps.add((r["window"], int(q)))
    first = np.array([r["t"] == 1 for r in arrived])
    return dict(
        tau=float(tau),
        logs=len({r["log"] for r in arrived}),
        windows=len(base),
        sweeps=9 * len(base),
        rays=len(arrived),
        gates=flags.size,
        eligible_gates=int(eligible.sum()),
        eligible_differences=int((eligible & flags).sum()),
        differences=int(flags.sum()),
        incident_logs=len(logs),
        incident_windows=len(windows),
        incident_sweeps=len(sweeps),
        handoff_differences=int((~eligible[first]).sum()),
        joint_only_release=int((flags & release).sum()),
        projected_only_release=int((flags & projected_release).sum()),
        occupied_joint_only_release=int((flags & occ & release).sum()),
        occupied_projected_only_release=int((flags & occ & projected_release).sum()),
        two_sided_pass=int(passed.sum()),
        structural_pass=int(structural.sum()),
        projected_releases=int(projected_release.sum()),
        passed_projected_releases=int((passed & projected_release).sum()),
        vacuous_or_passed=int((~projected_release | passed).sum()),
        near_threshold=int(((abs(jr - tau) < 1.0e-10) | (abs(pr - tau) < 1.0e-10)).sum()),
    )


def per_log(arrived):
    windows = defaultdict(list)
    for r in arrived:
        windows[r["window"]].append(r)
    log_windows = defaultdict(list)
    for steps in windows.values():
        last = steps[-1]
        assert last["t"] == len(steps)
        row = {}
        for reader in ("joint", "projected"):
            prob = [r["predictive_" + reader] for r in steps]
            row[reader + "_nll"] = -np.mean(np.log(prob))
            row[reader + "_brier"] = np.mean((np.asarray(last[reader]) - last["labels"]) ** 2)
        log_windows[last["log"]].append(row)
    return {
        log: {k: float(np.mean([r[k] for r in block])) for k in block[0]}
        for log, block in log_windows.items()
    }


def cluster_ci(sample, indices):
    est = float(np.mean(sample))
    boot = sample[indices].mean(axis=1)
    return [est, *map(float, np.quantile(boot, [0.025, 0.975]))]


def main(out):
    arm_scores, counts, log_scores = {}, [], {}
    for name in CONFIG["models"]:
        with gzip.open(out / (name + "_prefixes.jsonl.gz"), "rt") as f:
            records = [json.loads(line) for line in f]
        for order in ("point_time", "declared_slot"):
            part = [r for r in records if r["order"] == order]
            for band in ("all", "none", "low", "dense"):
                cohort = [r for r in part if band == "all" or r["severity"] == band]
                counts.extend(
                    dict(model=name, order=order, severity=band, **summarize(cohort, i))
                    for i in range(len(TAUS))
                )
            if order == "point_time":
                arm_scores[name] = per_log([r for r in part if r["t"]])
                for log, val in arm_scores[name].items():
                    log_scores.setdefault(log, {})[name] = val
    logs = sorted(log_scores)
    assert len(logs) == 32
    indices = np.random.default_rng(1092026).integers(0, len(logs), size=(20000, len(logs)))
    scores = {}
    for name in CONFIG["models"]:
        scores[name] = {}
        for score in ("joint_nll", "projected_nll", "joint_brier", "projected_brier"):
            vals = np.array([log_scores[l][name][score] for l in logs])
            scores[name][score] = cluster_ci(vals, indices)
            if name != "nominal":
                nominal = np.array([log_scores[l]["nominal"][score] for l in logs])
                scores[name][score + "_minus_nominal"] = cluster_ci(vals - nominal, indices)
        for endpoint in ("brier", "nll"):
            delta = np.array(
                [
                    log_scores[l][name]["joint_" + endpoint]
                    - log_scores[l][name]["projected_" + endpoint]
                    for l in logs
                ]
            )
            scores[name]["joint_minus_projected_" + endpoint] = cluster_ci(delta, indices)
    write(out / "gate_counts.json", counts)
    write(out / "predictive_scores.json", scores)
    write(out / "paired_log_scores.json", log_scores)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Directory with prefix streams")
    main(parser.parse_args().out)
