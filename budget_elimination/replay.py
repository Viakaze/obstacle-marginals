"""Replay the sensitivity, information-budget and elimination experiments."""

import argparse
import json
from pathlib import Path

import budget
import elimination
import frontier
import integer_actions
import kernel_sensitivity
import planner
import road
import wide


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Extracted budget_elimination data directory.")
    parser.add_argument("output", type=Path, help="New directory for the results.")
    args = parser.parse_args()
    cohort = args.data / "retrospective_cohort"

    args.output.mkdir(parents=True, exist_ok=False)
    sensitivity = args.output / "sensitivity"
    information = args.output / "information_budget"
    sensitivity.mkdir()
    road.run(cohort, sensitivity)
    integer_actions.crosscheck(cohort, sensitivity)
    kernel_sensitivity.run(cohort, sensitivity)
    planner.run(sensitivity / "planner.json")

    budget.main(args.data, information)
    wide.main(args.data, information)
    frontier.check(args.data, information)

    out = args.output / "elimination"
    out.mkdir()
    result = elimination.run(cohort)
    (out / "results.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
