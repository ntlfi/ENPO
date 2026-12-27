"""Build NashBench's reference data from the public ENPO checkpoints."""

import argparse
import csv
import json
from operator import itemgetter
from pathlib import Path

# Keep paper ablations out of the leaderboard.
MODELS = {"Llama-3-8B-Instruct", "Qwen3-8B"}
METHODS = {"Base", "DENPO learner", "DENPO explorer", "INPO", "ONPO", "SPPO", "Iterative DPO"}
TRIAL = ("model", "method", "inverse_step", "tau", "run")
SCORES = ("ae2_mini_lc", "ae2_turbo_lc", "mt_bench", "arena_hard")
FIELDS = (*TRIAL, "iteration", *SCORES)


def build(source, records, download):
    # Each trial's checkpoints share the same UTC training date and hardware.
    key = itemgetter(*TRIAL)
    with Path(__file__).with_name("training.csv").open(encoding="utf-8", newline="") as f:
        metadata = {key(r): (r["training_date"], r["machine"]) for r in csv.DictReader(f)}

    # Preserve source order for ties, blank scores as null, and the published precision.
    with source.open(encoding="utf-8", newline="") as f:
        rows = [{col: row[col] for col in FIELDS} for row in csv.DictReader(f)
                if row["model"] in MODELS and row["method"] in METHODS]
    if {row["model"] for row in rows if row["method"] == "Base"} != MODELS:
        raise ValueError("Each model must have a base checkpoint")

    dataset = []
    for row in rows:
        date, machine = metadata.get(key(row), ("", ""))
        entry = dict(row, training_date=date, machine=machine)
        for metric in SCORES:
            entry[metric] = float(row[metric]) if row[metric] else None
        dataset.append(entry)

    records.parent.mkdir(parents=True, exist_ok=True)
    records.write_text(json.dumps(dataset, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    download.parent.mkdir(parents=True, exist_ok=True)
    with download.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["trial_id" if col == "run" else col for col in FIELDS])
        writer.writerows(row.values() for row in rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("records", type=Path)
    parser.add_argument("download", type=Path)
    args = parser.parse_args()
    build(args.source, args.records, args.download)
