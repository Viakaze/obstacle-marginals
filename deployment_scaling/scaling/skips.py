"""Enumerate declared slots before checking whether a target point was matched."""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
import numpy as np
from series import read, save


def main(exp, out):
    rows = []
    counts = Counter()
    for f in sorted((exp / "geometry").glob("*/model.npz")):
        wid = f.parent.name
        ap = exp / "arrivals" / (wid + ".json")
        pts = read(ap)["indices"]
        with np.load(f) as data:
            world = data["world"]
            n = world.shape[1]
            bg = data["bins"][0]
            m = len(bg)
            profile = data["mode_bins"]
            assert profile.shape == (n, 5, m)
            actual = profile < bg
            nobj = actual.any(axis=1).sum(axis=0)
        for j in range(m):
            own = int(nobj[j])
            matched = j in pts
            rows.append(dict(window=wid, slot=j, candidates=own, matched=matched))
            counts["declared"] += 1
            counts["matched" if matched else "skipped"] += 1
            counts["shared" if own > 1 else "single_or_empty"] += 1
            counts[
                ("shared" if own > 1 else "single_or_empty")
                + ("_matched" if matched else "_skipped")
            ] += 1
    counts["windows_with_skip"] = len({r["window"] for r in rows if not r["matched"]})
    counts["logs_with_skip"] = len({r["window"].split("_")[0] for r in rows if not r["matched"]})
    save(out / "skips.json", dict(counts=counts, rows=rows))
    print(counts)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("cohort", type=Path, help="Cohort directory")
    p.add_argument("out", type=Path, help="Output directory")
    args = p.parse_args()
    main(args.cohort, args.out)
