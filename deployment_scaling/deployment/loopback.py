"""Two-process TCP replay of one persistent map-server/planner connection."""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from multiprocessing import get_context
from statistics import median
from time import perf_counter_ns
import json
import math
import socket
import struct

BUNDLES = {
    0: ["certified_signed.bin"],
    1: ["product_once.bin", "pair.bin"],
    2: ["pair.bin"],
    3: ["product_once.bin", "release.bin"],
    4: ["release.bin"],
    5: ["certified_signed.bin"],
    6: [],
}
ARMS = {
    0: "eager_exact",
    1: "pair_empty",
    2: "pair_existing",
    3: "release_empty",
    4: "release_existing",
}


def get_n(sock, n):
    data = bytearray()
    while len(data) < n:
        segment = sock.recv(n - len(data))
        if not segment:
            raise EOFError("Peer closed a partial frame")
        data.extend(segment)
    return bytes(data)


def contents(root, w, op):
    folder = root / f"{w:03d}"
    return b"".join((folder / f).read_bytes() for f in BUNDLES[op])


def serve(root, ready):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen(1)
        ready.send(listener.getsockname()[1])
        ready.close()
        conn, _ = listener.accept()
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            while True:
                op, w = struct.unpack("!BH", get_n(conn, 3))
                if op == 255:
                    break
                data = contents(root, w, op)
                conn.sendall(struct.pack("!I", len(data)) + data)


def percentile(vals, k):
    vals = sorted(vals)
    return vals[math.ceil(k * len(vals)) - 1]


def stats(vals):
    return dict(median_ms=median(vals), p95_ms=percentile(vals, 0.95), max_ms=max(vals))


def run(root, out):
    windows = json.loads((root / "windows.json").read_text())
    expected = {(w["id"], op): contents(root, w["id"], op) for w in windows for op in BUNDLES}
    ctx = get_context("spawn")
    receiver, sender = ctx.Pipe(False)
    server = ctx.Process(target=serve, args=(root, sender))
    server.start()
    sender.close()
    if not receiver.poll(10):
        server.terminate()
        server.join()
        raise RuntimeError("TCP server did not report readiness")
    port = receiver.recv()
    receiver.close()
    results = []
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=10) as client:
            client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

            def exchange(i, op):
                stamp = perf_counter_ns()
                client.sendall(struct.pack("!BH", op, i))
                (length,) = struct.unpack("!I", get_n(client, 4))
                received = get_n(client, length)
                elapsed = (perf_counter_ns() - stamp) * 1.0e-6
                assert received == expected[i, op]
                return elapsed, length

            for rep in range(6):  # first full pass warms filesystem and interpreter
                for ix, w in enumerate(windows):
                    i = w["id"]
                    if ix % 10 == 0:
                        ms, _ = exchange(i, 6)
                        if rep:
                            results.append(dict(rep=rep, id=i, arm="ping", stage="rtt", ms=ms, B=0))
                    for j in range(5):
                        code = (j + ix + rep) % 5
                        arm = ARMS[code]
                        mode = "pair" if code in (1, 2) else "release"
                        calls = [("initial", code)]
                        if code and w[mode] is not None:
                            calls.append(("fetch", 5))
                        for stage, op in calls:
                            ms, B = exchange(i, op)
                            if rep:
                                results.append(
                                    dict(rep=rep, id=i, arm=arm, stage=stage, ms=ms, B=B)
                                )
            client.sendall(struct.pack("!BH", 255, 0))
    finally:
        server.join(5)
        if server.is_alive():
            server.terminate()
            server.join()
    assert server.exitcode == 0
    summary = {}
    for arm in [*ARMS.values(), "ping"]:
        part = [r for r in results if r["arm"] == arm]
        once = [r for r in part if r["rep"] == 1]
        timing = {}
        for stage in set(r["stage"] for r in part):
            vals = defaultdict(list)
            for r in part:
                if r["stage"] == stage:
                    vals[r["id"]].append(r["ms"])
            timing[stage] = stats([median(v) for v in vals.values()])
        forecasts = {}
        for bandwidth, rtt in [(1, 20), (10, 2)]:
            waits = [
                rtt + 8 * (r["B"] + 7) / (bandwidth * 1000) for r in once if r["stage"] == "fetch"
            ]
            if waits:
                forecasts[f"{bandwidth}Mbps_{rtt}ms"] = stats(waits)
        summary[arm] = dict(
            payload_B=sum(r["B"] for r in once),
            framed_B=sum(r["B"] + 7 for r in once),
            calls=len(once),
            fetches=sum(r["stage"] == "fetch" for r in once),
            timing=timing,
            modelled_fetch=forecasts,
        )
    summary["policy"] = dict(
        prefix_decisions=sum(r["trace_len"] for r in windows),
        open_release=sum(r["open_release"] for r in windows),
        open_joint_release=sum(r["open_joint_release"] for r in windows),
        release_while_joint_holds=sum(r["unwarranted_release"] for r in windows),
    )
    out.mkdir(exist_ok=True, parents=True)
    for name, value in [("wire_trials", results), ("wire_summary", summary)]:
        (out / (name + ".json")).write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("payloads", type=Path, help="Prepared payload directory")
    parser.add_argument("out", type=Path, help="Output directory")
    args = parser.parse_args()
    run(args.payloads, args.out)
