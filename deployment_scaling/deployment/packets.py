"""Prepare actual binary cutoffs and trace calls for the loopback replay."""

from argparse import ArgumentParser
from collections import defaultdict
import math
import struct
import zlib
from pathlib import Path
import numpy as np

import certificates as screen
from grouped_risk import grouped, wire
from interval_reader import decide
from readers import read, save


def prepare(root, out):
    cohort_dir = root / "wire_replay_cohort"
    guard = root / "rounding_guard"
    rows = defaultdict(list)
    for r in read(guard / "prefixes.json"):
        rows[r["window"]].append(r)
    windows = {r["window"]: r for r in read(guard / "windows.json")}
    index = []
    for i, (wid, items) in enumerate(sorted(rows.items())):
        with np.load(cohort_dir / "geometry" / wid / "model.npz") as a:
            world, ev, bins, post = (a[k] for k in ("world", "ev", "bins", "posterior"))
        folder = out / f"{i:03d}"
        folder.mkdir(exist_ok=True)
        for name in ("certified_signed.bin", "product_once.bin"):
            data = (cohort_dir / "sent" / wid / name).read_bytes()
            (folder / name).write_bytes(data)
        packet = (folder / "product_once.bin").read_bytes()
        raw = zlib.decompress(packet[1:]) if packet[0:1] == b"Z" else packet[1:]
        n = world.shape[1]
        marginal = np.frombuffer(raw, dtype="<f8", count=n * 6, offset=len(raw) - 48 * n).reshape(
            n, 6
        )
        m = [screen.integers(v) for v in marginal]
        projected = [math.prod(m[i][a] for i, a in enumerate(w)) for w in world]
        groups = grouped(bins, ev, screen.integers(post), projected)
        c = windows[wid]
        cuts = []
        for q in range(9):
            low, hi = wire(groups, screen.score_certificate, q)
            if c["g1"][q]:
                low = max(low, float.fromhex(c["release_cut_hex"]))
                hi = min(hi, float.fromhex(c["hold_cut_hex"]))
            cuts.append((low, hi))
        pair = b"".join(struct.pack("<dd", *v) for v in cuts)
        one = b"".join(struct.pack("<d", v[0]) for v in cuts)
        (folder / "pair.bin").write_bytes(pair)
        (folder / "release.bin").write_bytes(one)
        refused = {"pair": [], "release": []}
        model_unsafe = 0
        delayed_joint_release = 0
        for r in items:
            q = r["q"]
            ok, imp = decide(r["lo"], r["hi"], *cuts[q])
            assert ok == r["guarded_pair"] and imp == r["guarded_imp"]
            if not ok:
                refused["pair"].append(r["t"])
            if not imp:
                refused["release"].append(r["t"])
            permitted = r["release"] and imp
            model_unsafe += permitted and not r["joint_release"]
            delayed_joint_release += not imp and r["joint_release"]
        index.append(
            dict(
                id=i,
                window=wid,
                pair=min(refused["pair"], default=None),
                release=min(refused["release"], default=None),
                open_release=len(refused["release"]),
                open_joint_release=delayed_joint_release,
                unwarranted_release=model_unsafe,
                trace_len=len(items),
            )
        )
    save(out / "windows.json", index)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Extracted deployment_scaling data directory")
    p.add_argument("out", type=Path, help="Output payload directory")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    prepare(args.root, args.out)
