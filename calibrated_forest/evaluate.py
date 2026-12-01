"""Evaluate an externally selected range likelihood on AV2 road windows."""

import argparse
import gzip
import io
import json
from pathlib import Path

import numpy as np

import geometry
import kitti_sensor

CONFIG = json.loads((Path(__file__).parent / "design.json").read_text())
TAUS = np.array(CONFIG["thresholds"])
GUARD = 1e-10


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.write_text(json.dumps(obj, indent=1, allow_nan=False) + "\n")


def score_cutoffs(groups, joint, projected, events, structural):
    order = np.argsort(groups, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(groups[order])) + 1]

    def aggregate(values):
        return np.add.reduceat(values[order], starts, axis=0)

    jp, pp = aggregate(joint), aggregate(projected)
    jhit = aggregate(joint[:, None] * events)
    x = aggregate(projected[:, None] * events) / pp[:, None]
    lows = np.full((len(TAUS), 9), np.inf)
    highs = np.full_like(lows, -np.inf)
    for u, tau in enumerate(TAUS):
        scores = (jhit - tau * jp[:, None]) / pp[:, None]
        for q in np.flatnonzero(~structural):
            coord, y = x[:, q], scores[:, q]
            low = np.min(coord[y >= 0], initial=np.inf)
            high = np.max(coord[y <= 0], initial=-np.inf)
            plus, minus = y > 0, y < 0
            if plus.any() and minus.any():
                pos, neg = y[plus, None], -y[None, minus]
                w = neg / (pos + neg)
                intersections = w * coord[plus, None] + (1 - w) * coord[None, minus]
                low, high = min(low, intersections.min()), max(high, intersections.max())
            lows[u, q], highs[u, q] = low, high
    return lows, highs


def history_state(data, law):
    states = data["world"]
    mass = np.prod(geometry.SINGLE[states], axis=1)
    for z, bins in zip(data["prefix_obs"], data["prefix_bins"].T):
        mass *= law[z, bins]
        mass /= mass.sum()
    projected = np.ones(len(mass))
    for col in states.T:
        marginal = np.bincount(col, weights=mass, minlength=6)
        projected *= marginal[col]
    return mass, projected / projected.sum()


def execute(data, times, labels, name, wid):
    epsilon, meters = CONFIG["models"][name]
    law = kitti_sensor.kernel(meters / 0.5, epsilon)
    hist_law = geometry.kernel(epsilon, meters, True) if name == "nominal" else law
    assert np.allclose(law.sum(axis=0), 1, atol=1e-13, rtol=0)
    states, events, bins = (data[k] for k in ("world", "ev", "bins"))
    joint, projected = history_state(data, hist_law)
    if name == "nominal":
        assert np.max(abs(joint - data["posterior"])) < 1e-12
    n = states.shape[1]
    hscope = geometry.scopes(data["prefix_bins"], n)
    fscope = geometry.scopes(bins, n)
    escope = geometry.scopes(events, n)
    multi = int((hscope.sum(axis=0) >= 2).sum())
    hcount = hscope.shape[1]
    band = "none" if multi == 0 else ("low" if 4 * multi < hcount else "dense")
    struct = np.array([geometry.exposure(hscope, fscope, col) for col in escope.T])
    groups = np.unique(bins, axis=0, return_inverse=True)[1].reshape(-1)
    lows, highs = score_cutoffs(groups, joint, projected, events, struct)
    common = dict(
        model=name,
        log=wid.split("_")[0],
        window=wid,
        history_rays=hcount,
        shared_history=multi,
        severity=band,
        labels=labels,
        structural=struct.tolist(),
    )
    streams = {}
    for order, sequence in [
        ("point_time", times["order"]),
        ("declared_slot", list(range(len(times["slots"])))),
    ]:
        p, r = joint.copy(), projected.copy()
        rows = []
        log_predictive = np.zeros(2)
        for t, i in enumerate([None, *sequence]):
            slot = z = offset = source_point = None
            pm = [None, None]
            if i is not None:
                slot, z = times["slots"][i], times["bins"][i]
                offset, source_point = times["offset_ns"][i], times["source_rows"][i]
                likelihood = law[z, bins[:, slot]]
                pm = [float(p @ likelihood), float(r @ likelihood)]
                log_predictive += np.log(pm)
                p = p * likelihood / pm[0]
                r = r * likelihood / pm[1]
            jscore, pscore = p @ events, r @ events
            release = pscore[None, :] <= TAUS[:, None]
            passes = (
                struct
                | ((pscore < TAUS[:, None] - GUARD) & (pscore < lows - GUARD))
                | ((pscore > TAUS[:, None] + GUARD) & (pscore > highs + GUARD))
            )
            exact_model_actions = jscore[None, :] <= TAUS[:, None]
            assert not np.any(passes & (release != exact_model_actions))
            assert np.max(abs(jscore[struct] - pscore[struct]), initial=0) < GUARD
            rows.append(
                dict(
                    **common,
                    order=order,
                    t=t,
                    slot=slot,
                    z=z,
                    offset_ns=offset,
                    source_point=source_point,
                    joint=jscore.tolist(),
                    projected=pscore.tolist(),
                    predictive_joint=pm[0],
                    predictive_projected=pm[1],
                    pass_masks=[sum(int(v) << q for q, v in enumerate(c)) for c in passes],
                )
            )
        streams[order] = rows, log_predictive
    time_rows, ll = streams["point_time"]
    slot_rows, other_ll = streams["declared_slot"]
    for method in ("joint", "projected"):
        assert np.max(abs(np.array(time_rows[-1][method]) - slot_rows[-1][method])) < 1e-12
    assert np.max(abs(ll - other_ll)) < 1e-12
    return time_rows + slot_rows


def main(cohort, fit, out):
    result = read(fit / "result.json")
    assert result["winner"] == dict(p_ignore_old=0.0, scale_bins=1.0, uniform_fraction=0.2)
    assert result["beams"] == 3802
    clocks = read(cohort / "point_times.json")
    labels = {row["id"]: row["labels"] for row in read(cohort / "box_labels.json")}
    assert set(clocks) == set(labels) and len(clocks) == 96
    out.mkdir(parents=True, exist_ok=True)
    for name in CONFIG["models"]:
        with (out / f"{name}_prefixes.jsonl.gz").open("wb") as raw:
            with gzip.GzipFile(fileobj=raw, mode="wb", filename="", mtime=0) as zipped:
                with io.TextIOWrapper(zipped, encoding="utf8") as rows:
                    for wid in sorted(clocks):
                        path = cohort / "geometry" / wid / "model.npz"
                        with np.load(path) as data:
                            results = execute(dict(data), clocks[wid], labels[wid], name, wid)
                        for value in results:
                            rows.write(
                                json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n"
                            )
        print(name, "completed", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cohort", type=Path, help="Cohort directory")
    ap.add_argument("fit", type=Path, help="KITTI fit directory")
    ap.add_argument("out", type=Path, help="Output directory")
    args = ap.parse_args()
    main(args.cohort, args.fit, args.out)
