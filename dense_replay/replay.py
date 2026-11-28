"""Run the dense-scene variable-elimination, certificate, support and route experiments."""

import argparse
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Extracted dense_replay data directory.")
    parser.add_argument("output", type=Path, help="New directory for the results.")
    parser.add_argument("--workers", type=int, default=4, help="Number of worker processes.")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")

    geometry = args.data / "all_candidate"
    returns = args.data / "all_candidate_arrivals"
    labels = args.data / "corridor_labels.json"
    args.output.mkdir(parents=True, exist_ok=False)
    scripts = Path(__file__).resolve().parent / "scripts"
    workers = ["--workers", str(args.workers)]
    for script, arguments in [
        ("validate_enumeration", [geometry, returns, args.output]),
        ("dense_audit", [geometry, returns, args.output, *workers]),
        ("certificate_audit", [geometry, returns, args.output, *workers]),
        ("support_counts", [geometry, returns, args.output]),
        ("route_labels", [geometry, returns, labels, args.output, *workers]),
    ]:
        subprocess.run([sys.executable, "-B", scripts / f"{script}.py", *arguments], check=True)


if __name__ == "__main__":
    main()
