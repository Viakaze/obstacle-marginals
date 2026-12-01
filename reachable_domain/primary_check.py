"""Range-by-range world enumeration for the retrospective cohort's two score-colliding sweeps."""

import argparse
from fractions import Fraction as F
from pathlib import Path
import json
import math
import numpy as np
from nominal import law, save


def check(inp, geo, out):
    summary = json.loads((out / "fitted.json").read_bytes())
    kernel, _ = law(inp / "kernel_f64le.bin")
    den = sum(row[0] for row in kernel)
    result = []
    for rec in summary:
        cases = [(q, r) for q, r in enumerate(rec["queries"]) if r["unsafe_paths"]]
        if not cases:
            continue
        name = rec["window"]
        with np.load(inp / name) as h, np.load(geo / ("forest__" + name)) as m:
            w = m["world"].tolist()
            cur = h["observed"].tolist()
            prior = [2, 8, 2, 2, 3, 3]
            joint = [
                math.prod(prior[v] for v in state)
                * math.prod(kernel[z][s] for z, s in zip(cur, sig))
                for state, sig in zip(w, h["bins"].tolist())
            ]
            marg = [
                [sum(mass for x, mass in zip(w, joint) if x[i] == v) for v in range(6)]
                for i in range(len(w[0]))
            ]
            proj = [math.prod(row[v] for row, v in zip(marg, x)) for x in w]
            bins = m["bins"][:, 0].tolist()
            for q, r in cases:
                event = m["ev"][:, q].tolist()
                scores = set()
                bad = []
                mass = 0
                for z in range(121):
                    j = [w * kernel[z][d] for w, d in zip(joint, bins)]
                    p = [w * kernel[z][d] for w, d in zip(proj, bins)]
                    x = F(sum(w for w, v in zip(p, event) if v), sum(p))
                    scores.add(x)
                    if x <= F(1, 10) and 10 * sum(w for w, v in zip(j, event) if v) > sum(j):
                        bad.append(z)
                        mass += sum(j)
                prob = F(mass, den * sum(joint))
                assert len(scores) == r["scores"] == 1 and len(bad) == r["unsafe_paths"]
                assert prob == F(r["mass"]["unsafe_release"])
                result.append(
                    dict(
                        window=name,
                        q=q,
                        bins=bad,
                        score=str(next(iter(scores))),
                        wrong_release_mass=str(prob),
                    )
                )
    save(out / "direct_checks.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("inp", type=Path, help="Fitted-law input directory")
    p.add_argument("geo", type=Path, help="Nominal world-geometry directory")
    p.add_argument("out", type=Path, help="Output directory containing fitted.json")
    a = p.parse_args()
    check(a.inp, a.geo, a.out)
