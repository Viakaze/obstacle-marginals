"""Fixed-handoff two-lidar origin sensitivity via re-association on Argoverse 2 scans."""

import argparse
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from proposals import detect


def read(p):
    return json.loads(p.read_text())


def xyz(t):
    return np.column_stack([t[k].to_numpy().astype(float) for k in "xyz"])


def se3(row):
    v = np.asarray(row, float)
    t = np.eye(4)
    t[:3, :3] = Rotation.from_quat(v[[1, 2, 3, 0]]).as_matrix()
    t[:3, 3] = v[4:]
    return t


def pack(a):
    return np.asanyarray(a).tolist()


def rays(P, origin, menu):
    delta = P - origin
    rr = np.linalg.norm(delta, axis=1)
    keep = np.where((delta[:, 0] > 0) & (rr > 0.2) & np.isfinite(rr))[0]
    directions = delta[keep] / rr[keep, None]
    tree = cKDTree(directions)
    out = {}
    used = set()
    for slot, d in enumerate(menu):
        distance = tree.query(d)[0]
        if distance > 2 * np.sin(np.deg2rad(0.25)):
            continue
        ids = tree.query_ball_point(d, distance + 1e-12)
        i = min(ids, key=lambda j: (np.linalg.norm(directions[j] - d), keep[j]))
        r = int(keep[i])
        if r in used:
            continue
        used.add(r)
        out[slot] = (r, int(np.clip(np.floor(2 * rr[r] + 0.5), 0, 120)))
    return out


def decisions(p, q, ev, bins, law, matches, times):
    out = {}
    for s, (_, z) in sorted(
        matches.items(), key=lambda e: (int(times[e[1][0]]), e[1][0])
    ):
        lk = law[z, bins[:, s]]
        p = p * lk
        p = p / p.sum()
        q = q * lk
        q = q / q.sum()
        out[s] = np.stack((p @ ev, q @ ev))
    return out


def run(data, raw, out):
    import pyarrow.feather as ft

    schedule = read(data / "schedule.json")
    records = []
    scene = None
    h = np.arange(121)
    lk = np.exp(-abs(h[:, None] - h[None, :]))
    law = 0.8 * lk / lk.sum(axis=0) + 0.2 / 121
    for w in schedule:
        wid = w["id"]
        log = raw / w["log"]
        geom = data / "geometry" / wid
        with np.load(geom / "model.npz") as m:
            common, menu, world, obs, hbin, bins, ev = [
                m[k]
                for k in [
                    "origin",
                    "menu",
                    "world",
                    "prefix_obs",
                    "prefix_bins",
                    "bins",
                    "ev",
                ]
            ]
        p = np.prod(np.array([0.1, 0.4, 0.1, 0.1, 0.15, 0.15])[world], axis=1)
        for j, z in enumerate(obs):
            p *= law[z, hbin[:, j]]
            p /= p.sum()
        q = np.prod(
            [np.bincount(v, weights=p, minlength=6)[v] for v in world.T], axis=0
        )
        q /= q.sum()
        target = log / "sensors/lidar" / f"{w['target']}.feather"
        t = ft.read_table(target)
        P = xyz(t)
        ring = t["laser_number"].to_numpy()
        times = t["offset_ns"].to_numpy()
        cal = ft.read_feather(
            log / "calibration/egovehicle_SE3_sensor.feather"
        ).set_index("sensor_name")
        cols = ["qw", "qx", "qy", "qz", "tx_m", "ty_m", "tz_m"]
        ori = cal.loc[["up_lidar", "down_lidar"], cols[-3:]].to_numpy()
        assert np.allclose(ori.mean(axis=0), common)
        a = read(data / "arrivals" / (wid + ".json"))
        base = rays(P, common, menu)
        assert base == {
            j: (r, z) for j, r, z in zip(a["indices"], a["source_rows"], a["bins"])
        }
        base_scores = decisions(p, q, ev, bins, law, base, times)
        base_final = next(reversed(base_scores.values()), np.stack((p @ ev, q @ ev)))
        if scene is None:
            pose = ft.read_feather(log / "city_SE3_egovehicle.feather").set_index(
                "timestamp_ns"
            )
            tr = np.linalg.solve(
                se3(pose.loc[w["target"], cols]), se3(pose.loc[w["history"], cols])
            )
            hp = xyz(ft.read_table(log / "sensors/lidar" / f"{w['history']}.feather"))
            prop = {v["id"]: v for v in detect(hp)}
            boxes = []
            for key in read(geom / "meta.json")["tracks"]:
                obj = prop[key]
                b = tr @ se3(obj["se3"])
                boxes.append(
                    [
                        *(b[:2, 3] - common[:2]),
                        *obj["dims"][:2],
                        float(np.arctan2(b[1, 0], b[0, 0])),
                    ]
                )
            subset = (hp @ tr[:3, :3].T + tr[:3, 3]) - common
            keep = (
                (subset[:, 0] > -1)
                & (subset[:, 0] < 42)
                & (abs(subset[:, 1]) < 14)
                & (subset[:, 2] > -1.25)
            )
            scene = dict(
                window=wid,
                cloud=pack(subset[keep][::6, :2]),
                boxes=boxes,
                returns=pack(P[[r for r, z in base.values()], :2] - common[:2]),
                paths=[
                    [5, dist, lat - 1, lat + 1]
                    for dist in (12, 20, 30)
                    for lat in (-3, 0, 3)
                ],
            )
        for flip in (0, 1):
            origin = ori[((ring >= 32).astype(int) ^ flip)]
            alt = rays(P, origin, menu)
            ds = decisions(p, q, ev, bins, law, alt, times)
            final = next(reversed(ds.values()), np.stack((p @ ev, q @ ev)))
            records.append(
                dict(
                    window=wid,
                    flip=flip,
                    baseline=len(base),
                    matched=len(alt),
                    overlap=len(base.keys() & alt.keys()),
                    row_changes=sum(
                        base[j][0] != alt[j][0] for j in base.keys() & alt.keys()
                    ),
                    bin_changes=sum(
                        base[j][1] != alt[j][1] for j in base.keys() & alt.keys()
                    ),
                    receiver_disagreements=sum(
                        int(np.count_nonzero((v[0] <= 0.1) != (v[1] <= 0.1)))
                        for v in ds.values()
                    ),
                    joint_terminal_action_changes=int(
                        np.count_nonzero((base_final[0] <= 0.1) != (final[0] <= 0.1))
                    ),
                    projected_terminal_action_changes=int(
                        np.count_nonzero((base_final[1] <= 0.1) != (final[1] <= 0.1))
                    ),
                    terminal_max_score_shift=float(np.max(abs(base_final - final))),
                    offset_m=float(np.linalg.norm(ori[0] - common)),
                )
            )
    out.mkdir(exist_ok=True, parents=True)
    (out / "scene.json").write_text(json.dumps(scene))
    (out / "per_window.json").write_text(json.dumps(records))
    summary = {}
    for flip in (0, 1):
        v = [r for r in records if r["flip"] == flip]
        summary[flip] = {
            k: sum(r[k] for r in v)
            for k in (
                "baseline",
                "matched",
                "overlap",
                "row_changes",
                "bin_changes",
                "receiver_disagreements",
                "joint_terminal_action_changes",
                "projected_terminal_action_changes",
            )
        }
        summary[flip]["offset_range_m"] = [
            min(r["offset_m"] for r in v),
            max(r["offset_m"] for r in v),
        ]
        summary[flip]["max_terminal_shift"] = max(
            r["terminal_max_score_shift"] for r in v
        )
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("data", type=Path, help="Extracted planning_lidar data directory")
    a.add_argument("raw", type=Path, help="Raw Argoverse 2 scan directory")
    a.add_argument("out", type=Path, help="Output directory")
    run(**vars(a.parse_args()))
