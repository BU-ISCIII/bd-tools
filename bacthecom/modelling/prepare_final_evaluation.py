#!/usr/bin/env python3
"""Build the three-run final evaluation config from the pooled selection manifest."""
import argparse
import copy
import json
from pathlib import Path


def prepare(training_config, selection_manifest, output_config, output_dir):
    config = json.loads(training_config.read_text(encoding="utf-8"))
    manifest = json.loads(selection_manifest.read_text(encoding="utf-8"))
    selected = manifest.get("selected_models", manifest.get("models", []))
    names = {entry.get("run") for entry in selected}
    if len(names) != 3 or None in names:
        raise ValueError("The final evaluation manifest must select three named pooled runs")
    available = {run["name"]: run for run in config["runs"]}
    missing = sorted(names - available.keys())
    if missing:
        raise ValueError(f"Selected runs are absent from training_config.json: {missing}")
    final = copy.deepcopy(config)
    final["output_dir"] = output_dir
    final["perform_rfecv"] = "nested"
    final["rfecv"]["step_fraction"] = 0.001
    final["rfecv"]["permutation_repeats"] = 3
    final["training"]["n_trials"] = 1000
    final["training"]["timeout_seconds"] = None
    final["benchmark_handoff"]["evaluation_scope"] = (
        "final pooled candidates; full nested grouped RFECV and extended Optuna search"
    )
    final["runs"] = [available[entry["run"]] for entry in selected]
    for run in final["runs"]:
        run["benchmark"]["selection"] = {"source": str(selection_manifest.resolve()), "cohort": "all"}
    output_config.parent.mkdir(parents=True, exist_ok=True)
    output_config.write_text(json.dumps(final, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-config", type=Path, required=True)
    parser.add_argument("--selection-manifest", type=Path, required=True)
    parser.add_argument("--output-config", type=Path, required=True)
    parser.add_argument("--output-dir", default="01-evaluation")
    args = parser.parse_args()
    prepare(args.training_config, args.selection_manifest, args.output_config, args.output_dir)
    print(f"Wrote {args.output_config}")


if __name__ == "__main__":
    main()
