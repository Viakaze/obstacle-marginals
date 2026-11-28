"""Compile finite-menu decision tables for nominal and calibrated range laws."""

import argparse
from pathlib import Path

import json

import calibrated
import nominal
import primary_check
import verify


def run_replay(data, output):
    inputs = data / "nominal"
    history = data / "fitted"
    output.mkdir(parents=True, exist_ok=False)
    first = output / "replayed_nominal"
    second = output / "replayed_primary"
    nominal.run(inputs, first)
    deep_cases = json.loads((first / "deep.json").read_text())
    nominal.save(
        first / "checks.json",
        {
            "cases": verify.base_cases(),
            "mirror": verify.mirror(),
            "wire": verify.brute_quantization(inputs, deep_cases),
        },
    )
    calibrated.run(history, inputs, second)
    primary_check.check(history, inputs, second)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Extracted reachable_domain data directory.")
    parser.add_argument("output", type=Path, help="New directory for the results.")

    args = parser.parse_args()
    run_replay(args.data.resolve(), args.output.resolve())
