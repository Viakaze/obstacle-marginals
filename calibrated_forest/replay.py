"""Replay the calibrated range models and draw the occlusion-stratified gate counts."""

import argparse
from pathlib import Path

import evaluate
import plot
import summarize
import verify_fit
import verify_primary


def run_replay(data, output):
    fit = data / "fit"
    cohort = data / "retrospective_cohort"
    output.mkdir(parents=True, exist_ok=False)
    verify_fit.audit(fit, output)
    evaluate.main(cohort, fit, output)
    summarize.main(output)
    verify_primary.audit(cohort, output, output)
    plot.render(output / "gate_counts.json", output / "fig5_kernel_threshold_occlusion.pdf")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Extracted calibrated_forest data directory.")
    parser.add_argument("output", type=Path, help="New directory for the results.")

    args = parser.parse_args()
    run_replay(args.data.resolve(), args.output.resolve())
