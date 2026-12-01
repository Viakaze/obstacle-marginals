"""Exposure and convex-hull certificates across all 288 dense all-candidate windows.

Decisions and projected risks are exact (rational arithmetic).  For every sweep that
Proposition 7 leaves open, the joint and projected signature tables of the components meeting the
sweep are computed by elimination in float64, multiplied over components, and reduced to the two
Proposition 8 cutoffs.  A gate is certified when the exact projected risk lies below t_R - 1e-9
(proposed release) or above t_H + 1e-9 (proposed hold).  Under two-way certification the exact
response is fetched at the first open post-arrival gate; release-only certification fetches at
the first open proposed release and accepts proposed holds locally.  Sweeps whose tables exceed
the size limits remain open.
"""

import argparse
import json
import sys
import time
from fractions import Fraction
from multiprocessing import Pool
from pathlib import Path

import numpy as np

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
LIMIT = 30_000_000  # entries of any elimination intermediate
GRID_CAP = 4_000_000  # signatures of a sweep after multiplying its components
MARGIN = 1e-9


def tables_for(comp, marg):
    """Signature tables of both readers; batch over sweeps, else per sweep, else None."""
    out = {}
    try:
        for reader in ("joint", "projected"):
            T, slots, _ = comp.signature_tables(reader, marg, limit=LIMIT)
            out[reader] = {q: T[[0, r]] for r, q in enumerate(comp.sweeps, start=1)}
        return out, slots, "batch"
    except dv.TooLarge:
        pass
    out = {"joint": {}, "projected": {}}
    slots = None
    for q in comp.sweeps:
        for reader in ("joint", "projected"):
            try:
                T, slots, _ = comp.signature_tables(
                    reader, marg, sweeps=[q], limit=LIMIT
                )
                out[reader][q] = T
            except dv.TooLarge:
                out[reader][q] = None
    return out, slots, "per-sweep"


def one_window(job):
    npz, arrivals = map(Path, job)
    w = dv.Window(npz, arrivals)
    T = len(w.arr)
    structural = w.structural()
    res = dict(
        id=npz.parent.name,
        log=npz.parent.name.split("_")[0],
        n=w.n,
        arrivals=T,
        structural_sweeps=int(sum(structural)),
        laws={},
    )
    for law_name in LAW_NAMES:
        exact, _ = dv.evaluate_window(w, law_name, exact=True)
        risk = {
            r: [[1 - exact[r][t][q] for q in range(w.nq)] for t in range(T + 1)]
            for r in exact
        }
        hist_law, law = dv.LAWS[law_name](True), dv.LAWS[law_name](False)
        start = time.perf_counter()
        comps = [dv.Component(w, o, (hist_law, law), False) for o in w.components]
        comps = [c for c in comps if c.sweeps]
        tabs, modes = {}, []
        for c in comps:
            if all(structural[q] for q in c.sweeps):
                continue
            marg = c.marginals()
            tabs[id(c)], _, mode = tables_for(c, marg)
            modes.append(mode)
        cut, status = {}, {}
        for q in range(w.nq):
            if structural[q]:
                status[q] = "structural"
                continue
            rel = [c for c in comps if q in c.sweeps]
            parts = []
            for c in rel:
                tj, tp = tabs[id(c)]["joint"].get(q), tabs[id(c)]["projected"].get(q)
                if tj is None or tp is None:
                    parts = None
                    break
                parts.append((tj, tp))
            if parts is None:
                status[q] = "table-limit"
                continue
            size = int(np.prod([p[0][0].size for p in parts])) if parts else 1
            if size > GRID_CAP:
                status[q] = "grid-limit"
                continue
            pj = cj = pp = cp = np.ones(1)
            for tj, tp in parts:
                tj, tp = tj / tj.max(), tp / tp.max()
                pj = np.multiply.outer(pj, tj[0]).reshape(-1)
                cj = np.multiply.outer(cj, tj[1]).reshape(-1)
                pp = np.multiply.outer(pp, tp[0]).reshape(-1)
                cp = np.multiply.outer(cp, tp[1]).reshape(-1)
            ok = pp > 0
            x = 1 - cp[ok] / pp[ok]
            for name, tau in TAUS.items():
                y = ((pj[ok] - cj[ok]) - float(tau) * pj[ok]) / pp[ok]
                cut[q, name] = dv.hull_cutoffs(x, y)
            status[q] = "hull"
        writer_s = time.perf_counter() - start
        row = dict(
            writer_s=writer_s,
            table_modes=modes,
            status={
                k: sum(v == k for v in status.values())
                for k in ("structural", "hull", "table-limit", "grid-limit")
            },
            taus={},
        )
        for name, tau in TAUS.items():
            gates = []  # post-arrival gates: (t, q, proposed release, joint release, kind)
            unsound = 0
            for t in range(1, T + 1):
                for q in range(w.nq):
                    rp, rj = risk["projected"][t][q], risk["joint"][t][q]
                    prop, joint = rp <= tau, rj <= tau
                    kind = None
                    if status[q] == "structural":
                        kind = "structural"
                    elif status[q] == "hull":
                        t_r, t_h = cut[q, name]
                        x = float(rp)
                        if prop and x < t_r - MARGIN:
                            kind = "hull-release"
                        elif (not prop) and x > t_h + MARGIN:
                            kind = "hull-hold"
                    if kind and prop != joint:
                        unsound += 1
                    gates.append((t, q, prop, joint, kind))
            open_gates = [g for g in gates if g[4] is None]
            open_release = [g for g in open_gates if g[2]]
            fetch_two = min((g[0] for g in open_gates), default=None)
            fetch_rel = min((g[0] for g in open_release), default=None)
            # release-only: local decisions before the fetch (all if none); count conservative holds
            local = [g for g in gates if fetch_rel is None or g[0] < fetch_rel]
            false_release = sum(g[2] and not g[3] for g in local)
            conservative = sum((not g[2]) and g[3] for g in local)
            two_disagree = sum(
                g[2] != g[3] for g in gates if fetch_two is None or g[0] < fetch_two
            )
            row["taus"][name] = dict(
                gates=len(gates),
                certified=len(gates) - len(open_gates),
                structural=sum(g[4] == "structural" for g in gates),
                hull_release=sum(g[4] == "hull-release" for g in gates),
                hull_hold=sum(g[4] == "hull-hold" for g in gates),
                proposed_release=sum(g[2] for g in gates),
                open_release=len(open_release),
                disagreements=sum(g[2] != g[3] for g in gates),
                disagreements_open=sum(g[2] != g[3] for g in open_gates),
                unsound=unsound,
                fetch_two_way=fetch_two is not None,
                fetch_release_only=fetch_rel is not None,
                release_only_false_release=false_release,
                release_only_conservative_holds=conservative,
                two_way_local_disagreements=two_disagree,
            )
        res["laws"][law_name] = row
    return res


def summarize(rows, select):
    sel = [r for r in rows if select(r)]
    out = dict(windows=len(sel), logs=len({r["log"] for r in sel}), settings={})
    for law in LAW_NAMES:
        st = {
            k: sum(r["laws"][law]["status"][k] for r in sel)
            for k in ("structural", "hull", "table-limit", "grid-limit")
        }
        out[f"sweep_status_{law}"] = st
        ws = sorted(r["laws"][law]["writer_s"] for r in sel)
        out[f"writer_s_{law}"] = dict(
            median=ws[len(ws) // 2] if ws else None,
            p95=ws[int(0.95 * len(ws))] if ws else None,
            max=ws[-1] if ws else None,
        )
        for name in TAUS:
            cells = [r["laws"][law]["taus"][name] for r in sel]
            agg = (
                {
                    k: sum(c[k] for c in cells)
                    for k in cells[0]
                    if not isinstance(cells[0][k], bool)
                }
                if cells
                else {}
            )
            agg["fetch_two_way_windows"] = sum(c["fetch_two_way"] for c in cells)
            agg["fetch_release_only_windows"] = sum(
                c["fetch_release_only"] for c in cells
            )
            agg["conservative_hold_windows"] = sum(
                c["release_only_conservative_holds"] > 0 for c in cells
            )
            out["settings"][f"{law}@{name}"] = agg
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("geometry", type=Path, help="All-candidate geometry directory")
    ap.add_argument("returns", type=Path, help="Matched-returns directory")
    ap.add_argument("out", type=Path, help="Output directory")
    ap.add_argument("--workers", type=int, default=6, help="Worker process count")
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
        limits=dict(elimination_entries=LIMIT, grid_signatures=GRID_CAP, margin=MARGIN),
        wall_s=time.time() - start,
    )
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "certificate_windows.json").write_text(
        json.dumps(rows, indent=1, sort_keys=True) + "\n"
    )
    (a.out / "certificate_summary.json").write_text(
        json.dumps(summary, indent=1, sort_keys=True) + "\n"
    )
    print(json.dumps(summary["over_four"], indent=1))


if __name__ == "__main__":
    main()
