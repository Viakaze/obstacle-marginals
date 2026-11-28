"""Count post-arrival disagreements, accepted actions and terminal occupancy on the confirmation cohort."""

import argparse
import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path


THRESHOLDS = (0.01, 0.05, 0.10, 0.20)
MODELS = ("fitted", "nominal", "medium", "sharp")


def read_windows(path):
    windows = defaultdict(list)
    with gzip.open(path, "rt") as stream:
        for line in stream:
            row = json.loads(line)
            if row["order"] == "point_time":
                windows[row["window"]].append(row)
    return windows


def counts_at_threshold(windows, labels, arrivals, index, threshold):
    gates = Counter()
    terminal = Counter()
    incident_logs = set()
    incident_windows = 0
    for window, records in windows.items():
        initial = records[0]
        occupied = labels[window]
        expected_arrivals = arrivals[window]
        eligible = [
            (j <= threshold) == (p <= threshold)
            for j, p in zip(initial["joint"], initial["projected"], strict=True)
        ]
        if len(occupied) != len(eligible) or records[0]["t"] != 0:
            raise ValueError(f"Missing initial state or labels for {window}")
        if len(records) != 1 + len(expected_arrivals):
            raise ValueError(
                f"Incomplete arrival prefix for {window}: expected {len(expected_arrivals)} "
                f"post-arrival steps, got {len(records) - 1}"
            )
        observed_arrivals = Counter((row["slot"], row["z"]) for row in records[1:])
        if observed_arrivals != Counter(expected_arrivals):
            raise ValueError(
                f"Matched (slot, z) arrivals do not match arrivals/{window}.json"
            )
        incident = False
        for step, row in enumerate(records[1:], 1):
            if row["t"] != step:
                raise ValueError(f"Missing point-time prefix for {window}")
            mask = row["pass_masks"][index]
            for corridor, (j, p) in enumerate(
                zip(row["joint"], row["projected"], strict=True)
            ):
                disagreement = (j <= threshold) != (p <= threshold)
                accepted = bool(mask & (1 << corridor))
                gates["gates"] += 1
                gates["differences"] += disagreement
                gates["eligible_gates"] += eligible[corridor]
                gates["eligible_differences"] += eligible[corridor] and disagreement
                gates["two_sided_pass"] += accepted
                gates["certified_disagreements"] += accepted and disagreement
                gates["projected_releases"] += p <= threshold
                gates["passed_projected_releases"] += accepted and p <= threshold
                incident |= eligible[corridor] and disagreement
        if incident:
            incident_windows += 1
            incident_logs.add(initial["log"])
        for box, j, p in zip(
            occupied, records[-1]["joint"], records[-1]["projected"], strict=True
        ):
            terminal["occupied"] += bool(box)
            terminal["clear"] += not box
            terminal["joint_false_release"] += box and j <= threshold
            terminal["projected_false_release"] += box and p <= threshold
            terminal["joint_false_hold"] += not box and j > threshold
            terminal["projected_false_hold"] += not box and p > threshold
    return {
        "gates": gates,
        "logs_with_eligible_disagreement": len(incident_logs),
        "windows_with_eligible_disagreement": incident_windows,
        "terminal": terminal,
    }


def recount(cohort):
    labels = json.loads((cohort / "box_labels.json").read_text())
    schedule = json.loads((cohort / "schedule.json").read_text())
    scheduled = {row["id"] for row in schedule}
    if set(labels) != scheduled:
        raise ValueError("The terminal labels do not cover the scheduled windows.")
    arrivals_dir = cohort / "arrivals"
    arrivals = {}
    for wid in sorted(scheduled):
        arr_path = arrivals_dir / f"{wid}.json"
        if not arr_path.is_file():
            raise FileNotFoundError(f"Missing matched arrivals file for {wid}: {arr_path}")
        arr = json.loads(arr_path.read_text())
        arrivals[wid] = list(zip(arr["indices"], arr["bins"], strict=True))
    result = {
        "logs": len({row["log"] for row in schedule}),
        "windows": len(scheduled),
        "models": {},
    }
    for model in MODELS:
        windows = read_windows(cohort / "prefixes" / f"{model}_prefixes.jsonl.gz")
        if set(windows) != scheduled:
            raise ValueError(f"Incomplete point-time windows for the {model} model")
        result["models"][model] = {
            str(threshold): counts_at_threshold(
                windows, labels, arrivals, index, threshold
            )
            for index, threshold in enumerate(THRESHOLDS)
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "cohort", type=Path, help="Extracted prospective data directory"
    )
    parser.add_argument("output", type=Path, help="Output JSON file")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(recount(args.cohort), indent=2) + "\n")
