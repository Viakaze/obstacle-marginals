"""Exact two-reader comparison across all 288 dense all-candidate windows.

Inputs are the per-window geometry (input.npz) and measured returns.  For each
window and each range law (nominal and KITTI-fitted), both readers are evaluated in
exact rational arithmetic after every received return, and gates are compared at
tau in {1/100, 1/20, 1/10, 1/5} (release iff risk <= tau).  A second float64 pass
records the elimination time per window.
"""

import argparse
import json
import math
import sys
import time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path


HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
import dense_ve as dv

TAUS = {
    "0.01": Fraction(1, 100),
    "0.05": Fraction(1, 20),
    "0.10": Fraction(1, 10),
    "0.20": Fraction(1, 5),
}
LAW_NAMES = ("nominal", "fitted")


def route(gates):
    """20 m route rule: first released corridor among centre, +3 m, and -3 m (4, 5, 3)."""
    return next((k for k in (4, 5, 3) if gates[k]), -1)


def one_window(job):
    npz, arrivals = map(Path, job)
    w = dv.Window(npz, arrivals)
    structural = w.structural()
    T = len(w.arr)
    out = dict(
        id=npz.parent.name,
        cohort=npz.parent.parent.name,
        log=npz.parent.name.split("_")[0],
        n=w.n,
        arrivals=T,
        structural_sweeps=int(sum(structural)),
        laws={},
    )
    sizes = dict(
        marginal_numbers=6 * w.n,
        certificate_numbers=2 * (w.nq - sum(structural)),
        joint_log10_worlds=w.n * math.log10(6),
        geometry_bytes=int(
            w.d_raw.size + w.b_raw.size + w.obs_raw.size + math.ceil(w.h_raw.size / 8)
        ),
    )
    for law in LAW_NAMES:
        t0 = time.perf_counter()
        exact, info = dv.evaluate_window(w, law, exact=True)
        exact_s = time.perf_counter() - t0
        t1 = time.perf_counter()
        flt, finfo = dv.evaluate_window(w, law, exact=False)
        float_s = time.perf_counter() - t1
        # exact Proposition 7 check and float agreement
        for t in range(T + 1):
            for q in range(w.nq):
                if structural[q]:
                    assert exact["joint"][t][q] == exact["projected"][t][q], (
                        out["id"],
                        law,
                        t,
                        q,
                    )
                for r in ("joint", "projected"):
                    assert abs(float(exact[r][t][q]) - flt[r][t][q]) < 1e-12
        risk = {
            r: [[1 - exact[r][t][q] for q in range(w.nq)] for t in range(T + 1)]
            for r in exact
        }
        gaps = [
            [
                abs(float(risk["joint"][t][q] - risk["projected"][t][q]))
                for q in range(w.nq)
            ]
            for t in range(T + 1)
        ]
        row = dict(
            exact_s=exact_s,
            float_s=float_s,
            components=info["components"],
            largest_component=info["largest_component"],
            largest_table=finfo["largest_table"],
            signature_space=info["signature_space"],
            joint_update_s=finfo["joint_update_s"],
            marginal_s=finfo["marginal_s"],
            projected_update_s=finfo["projected_update_s"],
            max_post_gap=max(
                [0.0] + [gaps[t][q] for t in range(1, T + 1) for q in range(w.nq)]
            ),
            max_handoff_gap=max([0.0] + gaps[0]),
            taus={},
        )
        for name, tau in TAUS.items():
            gj = [
                [risk["joint"][t][q] <= tau for q in range(w.nq)] for t in range(T + 1)
            ]
            gp = [
                [risk["projected"][t][q] <= tau for q in range(w.nq)]
                for t in range(T + 1)
            ]
            handoff = [q for q in range(w.nq) if gj[0][q] != gp[0][q]]
            post = [
                (t, q)
                for t in range(1, T + 1)
                for q in range(w.nq)
                if gj[t][q] != gp[t][q]
            ]
            eligible = [(t, q) for t, q in post if q not in handoff]
            row["taus"][name] = dict(
                handoff=handoff,
                post=len(post),
                eligible=len(eligible),
                eligible_gates=T * (w.nq - len(handoff)),
                post_gates=T * w.nq,
                eligible_sweeps=sorted({q for _, q in eligible}),
                eligible_prefixes=sorted({t for t, _ in eligible}),
                projected_release_joint_hold=sum(
                    gp[t][q] and not gj[t][q] for t, q in post
                ),
                joint_release_projected_hold=sum(
                    gj[t][q] and not gp[t][q] for t, q in post
                ),
                eligible_projected_release=sum(
                    gp[t][q] and not gj[t][q] for t, q in eligible
                ),
                max_eligible_gap=max([0.0] + [gaps[t][q] for t, q in eligible]),
                post_routes=sum(route(gj[t]) != route(gp[t]) for t in range(1, T + 1)),
                structural_disagreements=sum(structural[q] for _, q in post),
            )
        out["laws"][law] = row
    out["sizes"] = sizes
    return out


def summarize(rows, select):
    sel = [r for r in rows if select(r)]
    res = dict(
        windows=len(sel),
        logs=len({r["log"] for r in sel}),
        post_gates=sum(r["laws"]["nominal"]["taus"]["0.10"]["post_gates"] for r in sel),
        candidates=[
            min((r["n"] for r in sel), default=None),
            max((r["n"] for r in sel), default=None),
        ],
        structural_sweeps=sum(r["structural_sweeps"] for r in sel),
        sweeps=9 * len(sel),
        settings={},
    )
    for law in LAW_NAMES:
        for name in TAUS:
            cell = [r["laws"][law]["taus"][name] for r in sel]
            res["settings"][f"{law}@{name}"] = dict(
                handoff=sum(len(c["handoff"]) for c in cell),
                post=sum(c["post"] for c in cell),
                eligible=sum(c["eligible"] for c in cell),
                eligible_gates=sum(c["eligible_gates"] for c in cell),
                eligible_windows=sum(c["eligible"] > 0 for c in cell),
                eligible_logs=len(
                    {r["log"] for r, c in zip(sel, cell) if c["eligible"]}
                ),
                post_windows=sum(c["post"] > 0 for c in cell),
                projected_release_joint_hold=sum(
                    c["projected_release_joint_hold"] for c in cell
                ),
                joint_release_projected_hold=sum(
                    c["joint_release_projected_hold"] for c in cell
                ),
                max_eligible_gap=max([0.0] + [c["max_eligible_gap"] for c in cell]),
                post_routes=sum(c["post_routes"] for c in cell),
                structural_disagreements=sum(
                    c["structural_disagreements"] for c in cell
                ),
            )
        res[f"max_post_gap_{law}"] = max(
            [0.0] + [r["laws"][law]["max_post_gap"] for r in sel]
        )
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("geometry", type=Path, help="All-candidate geometry directory")
    ap.add_argument("returns", type=Path, help="Matched-returns directory")
    ap.add_argument("out", type=Path, help="Output directory")
    ap.add_argument("--workers", type=int, default=12, help="Worker process count")
    a = ap.parse_args()
    files = sorted(a.geometry.glob("*/*/input.npz"))
    assert len(files) == 288
    jobs = []
    for npz in files:
        arr = (
            a.returns / npz.parent.parent.name / f"{npz.parent.name}.json"
        )
        jobs.append((str(npz), str(arr)))
    start = time.time()
    with Pool(a.workers) as pool:
        rows = pool.map(one_window, jobs, chunksize=1)
    rows.sort(key=lambda r: r["id"])
    strata = {"0-4": (0, 4), "5-10": (5, 10), "11-20": (11, 20), "21-39": (21, 39)}
    summary = dict(
        all=summarize(rows, lambda r: True),
        over_four=summarize(rows, lambda r: r["n"] > 4),
        strata={
            k: summarize(rows, lambda r, lo=lo, hi=hi: lo <= r["n"] <= hi)
            for k, (lo, hi) in strata.items()
        },
        wall_s=time.time() - start,
    )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "dense_windows.json").write_text(
        json.dumps(rows, indent=1, sort_keys=True) + "\n"
    )
    (a.out / "dense_summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps(summary["over_four"], indent=1))


if __name__ == "__main__":
    main()
