#!/usr/bin/env python3
"""Create a fixed-predictor autoencoder imputation benchmark plan."""
from __future__ import annotations

# When this file is executed directly, Python puts the directory containing
# ``types.py`` at the front of sys.path.  That shadows the standard-library
# ``types`` module during argparse/dataclasses startup.
import sys

if __package__ in {None, ""} and sys.path and sys.path[0].endswith("ml_benchmark"):
    sys.path.pop(0)

import argparse
import csv
import json
import shlex
from copy import deepcopy
from pathlib import Path

import pandas as pd
import yaml


STRATEGIES = ("masked_dae", "mixed_dae", "miwae")


def prepare(baseline_run: Path, output_dir: Path, top_n: int = 3) -> Path:
    rankings = baseline_run / "results/reports/model_rankings.csv"
    if not rankings.is_file():
        raise FileNotFoundError(f"Run collection first; missing {rankings}")
    table = pd.read_csv(rankings)
    required = {"status", "hospital", "target", "validation_rank", "model",
                "feature_view", "feature_set", "oversampling"}
    missing = required - set(table.columns)
    if missing:
        raise ValueError(f"Ranking report lacks columns: {sorted(missing)}")
    eligible = table[
        (table.status == "completed")
        & table.validation_rank.notna()
        & table.hospital.astype(str).str.casefold().eq("all")
    ].copy()
    if eligible.empty:
        raise ValueError("No completed pooled-cohort baseline jobs are available")
    eligible = eligible.sort_values(["target", "validation_rank", "global_index"], kind="stable")
    selected = eligible.groupby("target", sort=False, group_keys=False).head(top_n)

    base_config_path = baseline_run / "benchmark.yml"
    base_config = yaml.safe_load(base_config_path.read_text(encoding="utf-8")) or {}
    ae_config = deepcopy(base_config)
    ae_config["output_dir"] = str((output_dir / "results").resolve())
    ae_config.setdefault("data", {})["hospital_filter"] = "all"
    output_dir.mkdir(parents=True, exist_ok=False)
    (output_dir / "results/jobs").mkdir(parents=True)
    (output_dir / "logs").mkdir()
    (output_dir / "benchmark.yml").write_text(
        yaml.safe_dump(ae_config, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )

    ae = ae_config.get("autoencoder", {}) or {}
    latent_dimensions = ae.get("latent_dimensions", [16, 32])
    corruption_rates = ae.get("corruption_rates", [0.15, 0.30])
    initial_imputation = str(ae.get("initial_imputation", "median"))
    rows = []
    for row in selected.to_dict("records"):
        threshold = row.get(
            "effective_max_feature_missing_fraction",
            row.get("max_feature_missing_fraction"),
        )
        if pd.isna(threshold) or str(threshold).strip().lower() in {"", "none", "null", "nan"}:
            threshold = None
        else:
            threshold = float(threshold)
        for strategy in STRATEGIES:
            rates = [0.0] if strategy == "miwae" else corruption_rates
            for latent in latent_dimensions:
                for corruption in rates:
                    rows.append({
                        "global_index": len(rows),
                        "combination_name": _combination_name(
                            row, strategy, latent, corruption
                        ),
                        "task_type": row.get("task_type", "binary"),
                        "hospital": "all",
                        "target": row["target"], "model": row["model"],
                        "feature_view": row["feature_view"], "feature_set": row["feature_set"],
                        "oversampling": row.get("oversampling", "none"),
                        "imputation_method": initial_imputation,
                        "drop50": "yes" if threshold == 0.5 else "no",
                        "missingness_threshold": "none" if threshold is None else str(threshold),
                        "missingness_indicators": "true",
                        "threshold": "none" if threshold is None else str(threshold),
                        "strategy": strategy, "latent": str(latent),
                        "corruption": str(corruption),
                        "baseline_global_index": int(row["global_index"]),
                    })
    plan = output_dir / "autoencoder_plan.csv"
    with plan.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)
    # Keep the same matrix contract as the regular benchmark so the standard
    # collector can validate and report autoencoder jobs too.
    pd.DataFrame(rows).to_csv(output_dir / "job_matrix.csv", index=False)
    (output_dir / "autoencoder_selection.json").write_text(json.dumps({
        "baseline_run": str(baseline_run.resolve()), "top_n_per_target": top_n,
        "selection_rule": "best pooled baseline validation row per target; predictor settings are held fixed while missing-data strategy varies",
        "targets": sorted(selected.target.astype(str).unique()),
        "selected_baseline_jobs": selected[["target", "global_index", "model", "feature_view", "feature_set"]].to_dict("records"),
        "job_count": len(rows),
    }, indent=2) + "\n", encoding="utf-8")

    slurm = base_config.get("slurm", {}) or {}
    count = len(rows)
    script = f'''#!/bin/bash
# Auto-generated by prepare_autoencoder_benchmark.py
#SBATCH --job-name=bacthecom_ae
#SBATCH --array=0-{count - 1}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={int(slurm.get("cpus_per_task", 2))}
#SBATCH --mem={slurm.get("mem", "8G")}
#SBATCH --time={slurm.get("time", "06:00:00")}
#SBATCH --output={output_dir.resolve()}/logs/ae_%A_%a.out
#SBATCH --error={output_dir.resolve()}/logs/ae_%A_%a.err
set -euo pipefail
exec "${{PYTHON_BIN:-python3}}" "{Path(__file__).resolve()}" --run-job \\
  --plan {plan.resolve()} --config {(output_dir / "benchmark.yml").resolve()} --index "${{SLURM_ARRAY_TASK_ID}}"
'''
    (output_dir / "submit_autoencoder.sbatch").write_text(script, encoding="utf-8")
    print(f"Prepared {len(rows)} autoencoder jobs from {len(selected)} baseline jobs: {output_dir}")
    return output_dir


def _combination_name(row: dict, strategy: str, latent: object, corruption: object) -> str:
    """Stable, collision-free job folder name for one AE variant."""
    parts = [
        "ae", str(row["target"]), str(row["model"]), str(row["feature_view"]),
        str(row["feature_set"]), str(row.get("oversampling", "none")),
        strategy, f"latent_{latent}", f"corruption_{corruption}",
        f"baseline_{int(row.get('baseline_global_index', row['global_index']))}",
    ]
    return "__".join("".join(char if char.isalnum() or char in "._-" else "_" for char in part) for part in parts)


def run_job(plan: Path, config: Path, index: int) -> None:
    import subprocess
    import sys
    row = pd.read_csv(plan, keep_default_na=False).iloc[index].to_dict()
    # Plans generated before stable AE output names were added remain runnable.
    combination_name = row.get("combination_name") or _combination_name(
        row, row["strategy"], row["latent"], row["corruption"]
    )
    command = [sys.executable, str(Path(__file__).with_name("run_benchmark.py")),
               "--config", str(config), "--hospital", "all",
               "--target", str(row["target"]), "--model", str(row["model"]),
               "--feature-view", str(row["feature_view"]), "--feature-set", str(row["feature_set"]),
               "--oversampling", str(row["oversampling"]), "--missing-data-strategy", str(row["strategy"]),
               "--impute-numeric", str(row["imputation_method"]),
               "--missingness-threshold", str(row["threshold"]), "--missingness-indicators", "true",
               "--latent-dimension", str(row["latent"]), "--corruption-rate", str(row["corruption"]),
               "--combination-name", str(combination_name), "--global-index", str(row["global_index"])]
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("baseline_run", nargs="?")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--top-n", type=int, default=1)
    parser.add_argument("--run-job", action="store_true")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    if args.run_job:
        run_job(args.plan, args.config, args.index)
        return
    baseline = Path(args.baseline_run).resolve()
    output = args.output_dir or baseline.parent / "02-output_ml_benchmark_autoencoder"
    prepare(baseline, output, args.top_n)


if __name__ == "__main__":
    main()
