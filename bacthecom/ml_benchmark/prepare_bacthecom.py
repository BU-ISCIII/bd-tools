#!/usr/bin/env python3
"""Create one benchmark config per hospital selection and imputation method."""

from __future__ import annotations

import sys

if __package__ in {None, ""} and sys.path[0].endswith("ml_benchmark"):
    sys.path.pop(0)

import argparse
import csv
import json
from pathlib import Path

import yaml


COHORTS = ("cohort", "rs", "ryc", "vh")
IMPUTATIONS = ("mean", "median", "knn")
DROP_MISSINGNESS = (False, True)


def prepare(source_run: Path, run_dir: Path, template_path: Path) -> list[dict]:
    if not (source_run / "COMPLETE").exists():
        raise ValueError(f"Preprocessing run is incomplete: {source_run}")
    if run_dir.exists():
        raise FileExistsError(f"Benchmark run already exists: {run_dir}")
    source_run = source_run.resolve()
    datasets = {}
    for cohort in COHORTS:
        matches = list((source_run / cohort).glob("*_filtered.csv"))
        if len(matches) != 1:
            raise ValueError(f"Expected one filtered CSV in {source_run / cohort}")
        with matches[0].open(newline="") as handle:
            columns = next(csv.reader(handle))
        required = {"hospital", "mortalidad", "mortalidad_14_dias", "mortalidad_30_dias"}
        if not required.issubset(columns):
            raise ValueError(f"Missing required columns in {matches[0]}: {required - set(columns)}")
        datasets[cohort] = matches[0]

    template = yaml.safe_load(template_path.read_text())
    run_dir.mkdir(parents=True)
    data_dir = run_dir / "00-data"
    configs_dir = run_dir / "configs"
    data_dir.mkdir()
    configs_dir.mkdir()
    manifest = []
    for cohort, source in datasets.items():
        link = data_dir / f"{cohort}_filtered.csv"
        link.symlink_to(source)
        for method in IMPUTATIONS:
            for drop_50 in DROP_MISSINGNESS:
                scenario = f"{cohort}_{method}_drop50_{'yes' if drop_50 else 'no'}"
                config = yaml.safe_load(yaml.safe_dump(template))
                config["data"]["path"] = str(link.resolve())
                config["output_dir"] = str((run_dir / "results" / scenario).resolve())
                for policy in config["feature_policies"].values():
                    policy["impute_numeric"] = method
                    policy["max_feature_missing_fraction"] = 0.50 if drop_50 else None
                config_path = configs_dir / f"{scenario}.yml"
                config_path.write_text(yaml.safe_dump(config, sort_keys=False))
                manifest.append({
                    "scenario": scenario,
                    "cohort": cohort,
                    "imputation": method,
                    "drop_50_missingness": drop_50,
                    "data": str(source),
                    "config": str(config_path.resolve()),
                })
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True, type=Path)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--template", required=True, type=Path)
    args = parser.parse_args()
    scenarios = prepare(args.source_run, args.run_dir, args.template)
    print(f"Prepared {len(scenarios)} scenarios in {args.run_dir}")


if __name__ == "__main__":
    main()
