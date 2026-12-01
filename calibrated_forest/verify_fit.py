"""Verify range-law selection from 27 KITTI grid scores per window."""

import argparse
from collections import defaultdict
from pathlib import Path
import numpy as np

from evaluate import CONFIG, read, write


def audit(fit, output):
    result = read(fit / "result.json")
    bank = read(fit / "window_nll.json")
    sequences = defaultdict(list)
    all_rows = [r for r in bank["windows"] if r["n_beams"]]
    for row in all_rows:
        sequences[row["sequence"]].append(row)
    reference = np.array([np.mean([r["nll"] for r in rows], axis=0) for rows in sequences.values()])
    grid = reference.mean(axis=0)
    best = int(np.argmin(grid))
    assert np.max(abs(grid - np.array([r["mean_nll"] for r in result["grid"]]))) < 1e-12
    assert bank["parameters"][best] == CONFIG["fitted_model"]
    winners = [
        int(np.argmin(np.delete(reference, i, axis=0).mean(axis=0))) for i in range(len(reference))
    ]
    assert winners.count(best) == len(reference) == 20
    counts = sum(r["n_beams"] for r in all_rows)
    assert counts == 3802 and len(all_rows) == 106
    write(
        output / "fit_check.json",
        dict(
            grid_entries=len(grid),
            windows=len(all_rows),
            sequences=len(reference),
            measured_ranges=counts,
            winner=bank["parameters"][best],
            nll=float(grid[best]),
            leave_one_sequence_out_wins=winners.count(best),
            mean_nominal_nll=result["original_reference_nll"],
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fit", type=Path, help="KITTI fit directory")
    parser.add_argument("output", type=Path, help="Output directory")
    args = parser.parse_args()
    audit(args.fit, args.output)
