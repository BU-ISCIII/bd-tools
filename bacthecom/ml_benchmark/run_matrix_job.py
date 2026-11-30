#!/usr/bin/env python3
"""Dispatch one row from a generated benchmark job matrix."""
from __future__ import annotations

import sys

if sys.path and sys.path[0].endswith("ml_benchmark"):
    script_dir = sys.path.pop(0)
    sys.path.insert(0, script_dir.rsplit("/", 1)[0] or ".")

import argparse
import csv
import json
import subprocess
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matrix", required=True, type=Path)
    parser.add_argument("--index", required=True, type=int)
    parser.add_argument("--offset", type=int, default=0,
                         help="Global matrix offset for this Slurm array chunk.")
    parser.add_argument("--repo-root", type=Path)
    args = parser.parse_args()
    with args.matrix.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    global_index = args.offset + args.index
    if not 0 <= global_index < len(rows):
        raise IndexError(f"Matrix index {global_index} outside 0-{len(rows)-1}")
    row = rows[global_index]
    if int(row["global_index"]) != global_index:
        raise ValueError("Matrix rows must be ordered by contiguous global_index")
    run_dir = args.matrix.resolve().parent
    config_path = (run_dir / row["config"]).resolve()
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    output = Path(config["output_dir"]) / "jobs" / row["combination_name"] / "summary.json"
    if output.exists():
        status = json.loads(output.read_text(encoding="utf-8")).get("status")
        # A prior not_applicable result may become runnable after config or
        # input-schema changes, so only completed fits are immutable skips.
        if status == "completed":
            print(f"Skipping {status} job: {row['combination_name']}", flush=True)
            return
    repo_root = (args.repo_root or Path(__file__).resolve().parents[3]).resolve()
    runner = repo_root / "DOC/bd-tools/bacthecom/ml_benchmark/run_benchmark.py"
    command = [
        sys.executable, str(runner), "--config", str(config_path),
        "--input-csv", row["input_csv"], "--hospital", row["hospital"],
        "--impute-numeric", row["imputation_method"],
        "--missingness-threshold", row["max_feature_missing_fraction"],
        "--missing-data-strategy", row["missing_data_strategy"],
        "--missingness-indicators", row["missingness_indicators"].lower(),
        "--target", row["target"], "--model", row["model"],
        "--feature-view", row["feature_view"], "--feature-set", row["feature_set"],
        "--oversampling", row["oversampling"],
        "--encoder-architecture", row["encoder_architecture"],
        "--representation-strategy", row["representation_strategy"],
        "--combination-name", row["combination_name"], "--global-index", str(global_index),
    ]
    if row["latent_dimension"]:
        command.extend(["--latent-dimension", row["latent_dimension"]])
    if row["corruption_rate"]:
        command.extend(["--corruption-rate", row["corruption_rate"]])
    print(f"Global job {global_index}: {row['combination_name']}", flush=True)
    subprocess.run(command, cwd=repo_root, check=True)


if __name__ == "__main__":
    main()
