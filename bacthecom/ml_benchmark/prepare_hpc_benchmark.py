#!/usr/bin/env python3
"""Prepare one unified BACTHECOM run directory and global HPC job matrix."""
from __future__ import annotations

import sys

if sys.path and sys.path[0].endswith("ml_benchmark"):
    script_dir = sys.path.pop(0)
    sys.path.insert(0, script_dir.rsplit("/", 1)[0] or ".")

import argparse
import csv
import json
import re
import shlex
import shutil
from copy import deepcopy
from pathlib import Path

import yaml

PACKAGE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PACKAGE_DIR.parents[3]
from ml_benchmark.config import load_config  # noqa: E402
from ml_benchmark.scheduler import build_job_matrix  # noqa: E402
from ml_benchmark.run_paths import dated_output_path  # noqa: E402


def _run_path(output_root: Path, master: dict, version_name: str | None) -> Path:
    configured = master.get("output_dir")
    if configured:
        return dated_output_path(configured, output_root)
    suffix = f"_{version_name}" if version_name else ""
    label = f"{date.today():%Y%m%d}_benchmark{suffix}"
    path = output_root / label
    if version_name:
        return path
    version = 1
    while path.exists():
        version += 1
        path = output_root / f"{label}_v{version}"
    return path


def _write_array_scripts(run_dir: Path, n_jobs: int, slurm: dict) -> list[dict]:
    array_limit = min(1000, int(slurm.get("max_array_tasks", 1000)))
    if array_limit < 1:
        raise ValueError("slurm.max_array_tasks must be at least 1.")
    cpus = int(slurm.get("cpus_per_task", 2))
    for previous in run_dir.glob("submit_benchmark*.sbatch"):
        previous.unlink()
    chunks = []
    for chunk_number, start in enumerate(range(0, n_jobs, array_limit), start=1):
        count = min(array_limit, n_jobs - start)
        script_name = f"submit_benchmark_{chunk_number}.sbatch"
        script = f'''#!/bin/bash
#SBATCH --job-name={slurm.get("job_name", "bacthecom_benchmark")}_{chunk_number}
#SBATCH --array=0-{count - 1}
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={slurm.get("mem", "8G")}
#SBATCH --time={slurm.get("time", "06:00:00")}
#SBATCH --output=logs/benchmark_%A_%a.out
#SBATCH --error=logs/benchmark_%A_%a.err
set -euo pipefail
# Slurm executes a spool copy, so BASH_SOURCE is not the run directory.
RUN_DIR={shlex.quote(str(run_dir.resolve()))}
REPO_ROOT={shlex.quote(str(REPO_ROOT))}
MATRIX_OFFSET={start}
export OMP_NUM_THREADS="${{SLURM_CPUS_PER_TASK:-{cpus}}}"
export OPENBLAS_NUM_THREADS="${{SLURM_CPUS_PER_TASK:-{cpus}}}"
export MKL_NUM_THREADS="${{SLURM_CPUS_PER_TASK:-{cpus}}}"
export NUMEXPR_NUM_THREADS="${{SLURM_CPUS_PER_TASK:-{cpus}}}"
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
cd "${{REPO_ROOT}}"
"${{PYTHON_BIN:-python3}}" "${{RUN_DIR}}/run_matrix_job.py" \\
  --matrix "${{RUN_DIR}}/job_matrix.csv" \\
  --index "${{SLURM_ARRAY_TASK_ID}}" \\
  --offset "${{MATRIX_OFFSET}}" \\
  --repo-root "${{REPO_ROOT}}"
'''
        (run_dir / script_name).write_text(script, encoding="utf-8")
        chunks.append({
            "script": script_name,
            "array_range": f"0-{count - 1}",
            "matrix_offset": start,
            "matrix_start": start,
            "matrix_end": start + count - 1,
            "job_count": count,
        })
    return chunks


def refresh_array_scripts(run_dir: Path, master_path: Path) -> Path:
    run_dir = run_dir.resolve()
    if not (run_dir / "job_matrix.csv").is_file():
        raise FileNotFoundError(f"No job_matrix.csv in {run_dir}")
    with (run_dir / "job_matrix.csv").open(newline="", encoding="utf-8") as stream:
        n_jobs = sum(1 for _ in csv.DictReader(stream))
    if n_jobs < 1:
        raise ValueError(f"Empty job matrix in {run_dir}")
    master = yaml.safe_load(master_path.resolve().read_text(encoding="utf-8"))
    chunks = _write_array_scripts(run_dir, n_jobs, master.get("slurm", {}))
    shutil.copy2(PACKAGE_DIR / "run_matrix_job.py", run_dir / "run_matrix_job.py")
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["array_limit"] = min(1000, int(master.get("slurm", {}).get("max_array_tasks", 1000)))
    manifest["array_chunks"] = chunks
    manifest["sbatch_files"] = [chunk["script"] for chunk in chunks]
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(chunks)} Slurm array script(s) for {n_jobs} matrix jobs in {run_dir}")
    return run_dir


def prepare(master_path: Path, output_root: Path, *, input_csv: Path | None = None,
            hospital: str | None = None, version_name: str | None = None) -> Path:
    master_path = master_path.resolve()
    output_root = output_root.resolve()
    master = yaml.safe_load(master_path.read_text(encoding="utf-8"))
    matrix_spec = master["matrix"]
    configured_csv = input_csv or Path(master["data"]["input_csv"])
    if not configured_csv.is_absolute():
        configured_csv = (Path.cwd() / configured_csv).resolve() if input_csv else (master_path.parent / configured_csv).resolve()
    if not configured_csv.is_file():
        raise FileNotFoundError(f"Combined cohort input CSV not found: {configured_csv}")
    data_config = master.get("data", {})
    hospital_column = data_config.get("hospital_column") or data_config.get("centro_column", "hospital")
    required = {hospital_column, "mortalidad", "mortalidad_7_dias", "mortalidad_14_dias", "mortalidad_30_dias"}
    with configured_csv.open(newline="", encoding="utf-8-sig") as stream:
        missing = required - set(next(csv.reader(stream)))
    if missing:
        raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")

    hospital_filters = [hospital] if hospital else matrix_spec.get("hospital_filters", matrix_spec.get("centro_filters", []))
    if not hospital_filters:
        raise ValueError("Set matrix.hospital_filters/centro_filters or pass --hospital.")
    if any(not isinstance(value, str) or not value.strip() for value in hospital_filters):
        raise ValueError(f"Invalid hospital filter list: {hospital_filters!r}")
    run_dir = _run_path(output_root, master, version_name)
    if run_dir.exists():
        existing_entries = {path.name for path in run_dir.iterdir()}
        jobs_dir = run_dir / "results" / "jobs"
        if (existing_entries != {"results", "benchmark.yml"}
                or not jobs_dir.is_dir() or any(jobs_dir.iterdir())):
            raise FileExistsError(f"Benchmark output folder already exists: {run_dir}")
    else:
        run_dir.mkdir(parents=True)
    results_dir = run_dir / "results"
    (results_dir / "jobs").mkdir(parents=True, exist_ok=True)
    config = deepcopy(master)
    config.pop("matrix", None)
    config["models"] = deepcopy(matrix_spec["algorithms"])
    config["feature_views"] = deepcopy(matrix_spec["feature_views"])
    config["data"]["input_csv"] = str(configured_csv)
    config["data"]["hospital_filter"] = "all"
    config.setdefault("tracking", {})["source_config"] = str(master_path)
    # The new missing_data_strategy axis owns AE expansion. Keep the base job
    # list to one non-AE representation; run_matrix_job selects the requested
    # AE variant explicitly for each generated row.
    config["autoencoder"] = dict(config.get("autoencoder", {}) or {})
    config["autoencoder"]["variants"] = [{"architecture": "none"}]
    config["output_dir"] = str(results_dir.resolve())
    config_path = run_dir / "benchmark.yml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True), encoding="utf-8")
    benchmark_config = load_config(config_path)
    model_jobs = build_job_matrix(benchmark_config)

    missing_strategies = matrix_spec.get("missing_data_strategies", matrix_spec.get("imputation_methods", ["median"]))
    missing_thresholds = matrix_spec.get("missingness_thresholds")
    if missing_thresholds is None:
        missing_thresholds = [scenario.get("max_feature_missing_fraction") for scenario in matrix_spec.get("missingness_scenarios", [{"max_feature_missing_fraction": None}])]
    missing_indicators = matrix_spec.get("missingness_indicators", [False])
    fields = ["global_index", "combination_name", "hospital", "input_csv", "imputation_method",
              "missing_data_strategy", "missingness_indicators", "drop50", "missingness_scenario", "max_feature_missing_fraction", "config", "job_index", "target", "task_type", "model",
              "feature_policy", "feature_view", "feature_set", "oversampling",
              "encoder_architecture", "representation_strategy", "latent_dimension",
              "corruption_rate", "mortality_loss_weight", "missingness_mask"]
    include_missingness_in_name = len(missing_thresholds) > 1 or len(missing_indicators) > 1
    ae_options = master.get("autoencoder", {}) or {}

    def encoder_rows(strategy):
        if strategy not in {"masked_dae", "mixed_dae", "miwae"}:
            return [{"architecture": "none", "representation": "imputation", "latent": "", "corruption": "0.0"}]
        architecture = {"masked_dae": "masked", "mixed_dae": "denoising", "miwae": "miwae"}[strategy]
        rates = [0.0] if strategy == "miwae" else ae_options.get("corruption_rates", [0.15, 0.30])
        return [
            {"architecture": architecture, "representation": "imputation", "latent": str(dimension), "corruption": str(rate)}
            for dimension in ae_options.get("latent_dimensions", [16, 32])
            for rate in rates
        ]
    rows = []
    for hospital_filter in hospital_filters:
        hospital_label = "all" if hospital_filter.strip().casefold() == "all" else hospital_filter.strip().lower()
        for strategy in missing_strategies:
            for threshold in missing_thresholds:
                scenario_name = "no_feature_drop" if threshold is None else f"drop{int(float(threshold) * 100)}"
                for indicator in missing_indicators:
                    indicator_name = "ind" if indicator else "noind"
                    method = strategy if strategy in {"median", "knn", "mice", "missforest", "native_nan"} else "median"
                    drop50 = "yes" if threshold == 0.5 else "no"
                    if strategy in {"masked_dae", "mixed_dae", "miwae"} and not indicator:
                        continue
                    for encoder in encoder_rows(strategy):
                        for job in model_jobs:
                            if strategy == "native_nan" and not job.model_name.startswith(("catboost", "xgboost", "lightgbm")):
                                continue
                            name_parts = [hospital_label, str(strategy), scenario_name, indicator_name, job.slug]
                            if encoder["architecture"] != "none":
                                name_parts.extend([encoder["architecture"], encoder["latent"], encoder["corruption"]])
                            combination = "__".join(name_parts)
                            rows.append({
                            "global_index": len(rows),
                            "combination_name": combination,
                            "hospital": hospital_filter,
                            "input_csv": str(configured_csv),
                            "imputation_method": method,
                            "missing_data_strategy": strategy,
                            "missingness_indicators": str(bool(indicator)),
                            "drop50": drop50,
                            "missingness_scenario": scenario_name,
                            "max_feature_missing_fraction": "none" if threshold is None else str(threshold),
                            "config": "benchmark.yml",
                            "job_index": job.index,
                            "target": job.target.name,
                            "task_type": job.target.task_type,
                            "model": job.model_name,
                            "feature_policy": job.feature_policy.name,
                            "feature_view": job.feature_view.name,
                            "feature_set": job.feature_set.name,
                            "oversampling": job.oversampling,
                            "encoder_architecture": encoder["architecture"],
                            "representation_strategy": encoder["representation"],
                            "latent_dimension": encoder["latent"],
                            "corruption_rate": encoder["corruption"],
                            "mortality_loss_weight": job.mortality_loss_weight,
                            "missingness_mask": job.missingness_mask,
                        })
    matrix_path = run_dir / "job_matrix.csv"
    with matrix_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "run_dir": str(run_dir),
        "results_dir": str(results_dir),
        "input_csv": str(configured_csv),
        "hospital_column": hospital_column,
        "hospital_filters": hospital_filters,
        "missing_data_strategies": missing_strategies,
        "missingness_thresholds": missing_thresholds,
        "missingness_indicators": missing_indicators,
        "algorithms": matrix_spec["algorithms"],
        "feature_views": [view["name"] for view in matrix_spec["feature_views"]],
        "target_count": len(benchmark_config.targets),
        "model_jobs_per_scenario": len(model_jobs),
        "scenario_count": len(hospital_filters) * len(missing_strategies) * len(missing_thresholds) * len(missing_indicators),
        "job_count": len(rows),
        "job_matrix": str(matrix_path),
        "config": str(config_path),
    }
    shutil.copy2(PACKAGE_DIR / "run_matrix_job.py", run_dir / "run_matrix_job.py")
    slurm = master.get("slurm", {})
    chunks = _write_array_scripts(run_dir, len(rows), slurm)
    manifest["array_limit"] = min(1000, int(slurm.get("max_array_tasks", 1000)))
    manifest["array_chunks"] = chunks
    manifest["sbatch_files"] = [chunk["script"] for chunk in chunks]
    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(rows)} matrix jobs in {run_dir}")
    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--master", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--input-csv", "--input_csv", type=Path, help="Override master data.input_csv.")
    parser.add_argument("--hospital", help="Prepare one hospital; 'all' uses all rows.")
    parser.add_argument("--version-name", help="Suffix for the date_benchmark folder name.")
    parser.add_argument("--refresh-array-scripts", type=Path,
                        help="Regenerate chunked Slurm scripts for an existing run folder.")
    args = parser.parse_args()
    if args.refresh_array_scripts:
        refresh_array_scripts(args.refresh_array_scripts, args.master)
        return
    prepare(args.master, args.output_root, input_csv=args.input_csv,
            hospital=args.hospital, version_name=args.version_name)


if __name__ == "__main__":
    main()
