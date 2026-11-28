"""Compare the readers, replay a local TCP connection and measure scaling by scene size."""

import argparse
from pathlib import Path

import os
import subprocess
import sys


def run_replay(data, output, skip_tcp):
    cohort = data / "retrospective_cohort"
    deployment = output / "deployment"
    scaling = output / "scaling"
    payloads = output / "payloads"
    output.mkdir(parents=True, exist_ok=False)
    code = Path(__file__).resolve().parent
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    commands = [
        ("deployment/readers.py", cohort, deployment),
        ("deployment/packets.py", data, payloads),
        ("scaling/series.py", data, scaling),
        ("scaling/skips.py", cohort, scaling),
    ]
    if not skip_tcp:
        commands.append(("deployment/loopback.py", payloads, deployment))
    for script, *paths in commands:
        subprocess.run([sys.executable, "-B", code / script, *paths], check=True, env=env)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Extracted deployment_scaling data directory.")
    parser.add_argument("output", type=Path, help="New directory for the results.")
    parser.add_argument(
        "--skip-tcp", action="store_true", help="Skip the local TCP timing experiment."
    )
    args = parser.parse_args()
    run_replay(args.data.resolve(), args.output.resolve(), args.skip_tcp)
