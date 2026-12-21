"""Generate fresh 10/20/30/all-feature training experiments; never submit jobs."""
import argparse
import copy
import hashlib
from pathlib import Path
import shlex
import sys

import yaml


def prepare(source, output, database, stages=None, budgets=(10, 20, 30), trials=1000, feature_map=None):
    source, output, database = Path(source).resolve(), Path(output).resolve(), Path(database).resolve()
    manifest = yaml.safe_load(source.read_text())
    if manifest.get("training_mode") != "benchmark_modelling":
        raise ValueError("Expected a benchmark_modelling manifest")
    config_path = Path(manifest["benchmark_config"])
    if not config_path.is_absolute():
        config_path = source.parent / config_path
    if hashlib.sha256(config_path.read_bytes()).hexdigest() != manifest["benchmark_config_sha256"]:
        raise ValueError("Source benchmark config checksum mismatch")
    config = yaml.safe_load(config_path.read_text())
    requested = stages or list(manifest["runs"])
    if not requested or set(requested) - manifest["runs"].keys():
        raise ValueError("Unknown or empty stage selection")
    if not database.is_file() or trials < 1 or any(b < 1 for b in budgets):
        raise ValueError("Require an existing database, positive budgets and trial count")
    lineage = None
    if feature_map is not None:
        import json
        lineage = json.loads(Path(feature_map).read_text())["transformed_to_original"]
        if not lineage or any(not isinstance(v, list) or not v or any(not isinstance(x, str) for x in v) for v in lineage.values()):
            raise ValueError("Invalid original-feature map")
    result = copy.deepcopy(manifest)
    result["benchmark_config"] = str(config_path)
    result["runs"] = {}
    commands = ["#!/usr/bin/env bash", "set -euo pipefail", ""]
    for name in requested:
        if not name.replace("_", "").isalnum():
            raise ValueError("Stage names must contain only letters, digits and underscores")
        for budget in [*dict.fromkeys(budgets), None]:
            key = f"{name}__features_{budget or 'all'}"
            run = copy.deepcopy(manifest["runs"][name])
            run["training_overrides"] = {"feature_selection": "shap_rfecv" if budget else "all",
                                         "max_features": budget, "min_features_to_select": 1}
            if lineage is not None:
                run["training_overrides"]["original_feature_map"] = lineage
                run["training_overrides"]["budget_unit"] = "original"
            result["runs"][key] = run
            destination = output / "runs" / key
            command = [sys.executable, "-m", "mepram.modelling.cli", "--benchmark-training",
                       "--benchmark-runs", str(output / "candidates.yml"), "--benchmark-stage", key,
                       "--database-file", str(database), "--output-dir", str(destination),
                       "--binary-trials", str(trials), "--cv-splits", "3", "--random-state", "42",
                       "--test-size", "0.35", "--optuna-storage", f"sqlite:///{output / (key + '.db')}",
                       "--optuna-study-prefix", key]
            if config["data"].get("weight_column"):
                command += ["--weight-column", config["data"]["weight_column"]]
            if run["target"] == "sepsis":
                command += ["--skip-level2", "--skip-level3"]
            commands += [f"# {key}: preserve existing results; use a new output directory to rerun.",
                         f"if [ -e {shlex.quote(str(destination))} ]; then echo {shlex.quote('Output exists: ' + str(destination))} >&2; exit 1; fi",
                         shlex.join(command), ""]
    output.mkdir(parents=True, exist_ok=False)
    (output / "candidates.yml").write_text(yaml.safe_dump(result, sort_keys=False))
    (output / "run_candidates.sh").write_text("\n".join(commands))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path, help="New experiment directory")
    parser.add_argument("--database", type=Path, required=True)
    parser.add_argument("--stage", action="append")
    parser.add_argument("--budgets", type=int, nargs="+", default=[10, 20, 30])
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--feature-map", type=Path, help="Lineage JSON; budgets count original variables when supplied")
    parser.add_argument("--budget-unit", choices=["original", "transformed"], default="original")
    args = parser.parse_args()
    if args.budget_unit == "original" and args.feature_map is None:
        parser.error("Original-variable budgets require --feature-map from preprocessing")
    if args.budget_unit == "transformed" and args.feature_map is not None:
        parser.error("--feature-map requires --budget-unit original")
    prepare(args.manifest, args.output, args.database, args.stage, args.budgets, args.trials, args.feature_map)


if __name__ == "__main__":
    main()
