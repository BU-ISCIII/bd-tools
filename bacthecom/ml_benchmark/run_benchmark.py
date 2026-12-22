#!/usr/bin/env python3
"""CLI entrypoint for the reusable predictive ML benchmark package."""

from __future__ import annotations

import sys

if __package__ in {None, ""}:
    script_dir = sys.path[0]
    if script_dir.endswith("ml_benchmark"):
        sys.path.pop(0)
        sys.path.insert(0, script_dir.rsplit("/", 1)[0] or ".")
        sys.path.insert(0, script_dir.rsplit("/", 2)[0] or ".")

import argparse
import json
from dataclasses import replace
from pathlib import Path

from ml_benchmark.config import load_config
from ml_benchmark.scheduler import (
    build_job_matrix,
    format_job_matrix,
    format_slurm_array,
    get_job_by_index,
    render_slurm_script,
    write_slurm_script,
)
from ml_benchmark.reporting import build_aggregate_report
from ml_benchmark.runner import get_output_dir, run_job


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Predictive ML benchmark runner.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--input-csv",
        "--input_csv",
        type=Path,
        help="Override data.input_csv for this invocation.",
    )
    parser.add_argument(
        "--hospital",
        help="Override data.hospital_filter; use 'all' to keep every hospital.",
    )
    parser.add_argument(
        "--impute-numeric",
        choices=["mean", "median", "knn", "mice", "missforest", "most_frequent", "native_nan"],
        help="Override numeric imputation for every model feature policy.",
    )
    parser.add_argument(
        "--drop50",
        choices=["yes", "no"],
        help="Apply or disable the 50%% feature-missingness cutoff.",
    )
    parser.add_argument(
        "--missingness-threshold",
        help="Feature missingness cutoff for this job, or 'none' to retain all features.",
    )
    parser.add_argument(
        "--missing-data-strategy",
        choices=["median", "knn", "mice", "missforest", "native_nan", "masked_dae", "mixed_dae", "miwae"],
    )
    parser.add_argument(
        "--missingness-indicators",
        choices=["true", "false"],
    )
    parser.add_argument(
        "--combination-name",
        help="Use this complete matrix combination as the per-job output folder.",
    )
    parser.add_argument("--global-index", type=int)
    parser.add_argument("--array-index", type=int)
    parser.add_argument("--target")
    parser.add_argument("--model")
    parser.add_argument("--feature-view")
    parser.add_argument("--feature-set")
    parser.add_argument("--oversampling")
    parser.add_argument("--encoder-architecture")
    parser.add_argument("--representation-strategy")
    parser.add_argument("--latent-dimension", type=int)
    parser.add_argument("--corruption-rate", type=float)
    parser.add_argument("--print-job-matrix", action="store_true")
    parser.add_argument("--print-slurm-array", action="store_true")
    parser.add_argument("--print-slurm-script", action="store_true")
    parser.add_argument("--write-slurm-script", type=Path)
    parser.add_argument("--build-report", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def select_jobs(args: argparse.Namespace, jobs):
    selected = jobs
    if args.array_index is not None:
        return [get_job_by_index(jobs, args.array_index)]
    if args.target:
        selected = [job for job in selected if job.target.name == args.target]
    if args.model:
        selected = [job for job in selected if job.model_name == args.model]
    if args.feature_view:
        selected = [
            job for job in selected if job.feature_view.name == args.feature_view
        ]
    if args.feature_set:
        selected = [job for job in selected if job.feature_set.name == args.feature_set]
    if args.oversampling:
        selected = [job for job in selected if job.oversampling == args.oversampling]
    if args.encoder_architecture:
        selected = [
            job for job in selected
            if job.encoder_architecture == args.encoder_architecture
        ]
    if args.representation_strategy:
        selected = [
            job for job in selected
            if job.representation_strategy == args.representation_strategy
        ]
    if args.latent_dimension is not None:
        selected = [job for job in selected if job.latent_dimension == args.latent_dimension]
    if args.corruption_rate is not None:
        selected = [job for job in selected if abs(job.corruption_rate - args.corruption_rate) < 1e-12]
    return selected


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    config = load_config(args.config)
    if args.input_csv is not None:
        config.raw.setdefault("data", {})["input_csv"] = str(args.input_csv)
    if args.hospital is not None:
        config.raw.setdefault("data", {})["hospital_filter"] = args.hospital
    if args.impute_numeric is not None:
        matrix = config.raw.setdefault("matrix", {})
        matrix["imputation_methods"] = [args.impute_numeric]
        for policy in config.raw.get("feature_policies", {}).values():
            policy["impute_numeric"] = args.impute_numeric
        for name, policy in config.feature_policies.items():
            config.feature_policies[name] = replace(policy, impute_numeric=args.impute_numeric)
    if args.drop50 is not None:
        threshold = 0.50 if args.drop50 == "yes" else None
        matrix = config.raw.setdefault("matrix", {})
        matrix["missingness_scenarios"] = [{"max_feature_missing_fraction": threshold}]
        for policy in config.raw.get("feature_policies", {}).values():
            policy["max_feature_missing_fraction"] = threshold
        for name, policy in config.feature_policies.items():
            config.feature_policies[name] = replace(policy, max_feature_missing_fraction=threshold)
    if args.missingness_threshold is not None:
        raw_threshold = str(args.missingness_threshold).strip().lower()
        threshold = None if raw_threshold in {"", "none", "null"} else float(raw_threshold)
        for policy in config.raw.get("feature_policies", {}).values():
            policy["max_feature_missing_fraction"] = threshold
        for name, policy in config.feature_policies.items():
            config.feature_policies[name] = replace(policy, max_feature_missing_fraction=threshold)
    if args.missing_data_strategy is not None:
        matrix = config.raw.setdefault("matrix", {})
        matrix["missing_data_strategies"] = [args.missing_data_strategy]
        matrix["missingness_thresholds"] = [
            None if args.missingness_threshold in {None, "", "none", "null"}
            else float(args.missingness_threshold)
        ]
        matrix["missingness_indicators"] = [
            args.missingness_indicators != "false"
        ]
    if args.combination_name:
        config.raw["job_context"] = {
            "job_slug": args.combination_name,
            "global_index": args.global_index,
            "hospital_filter": config.raw.get("data", {}).get("hospital_filter", "all"),
            "imputation_method": args.impute_numeric,
            "drop50": args.drop50,
            "missingness_threshold": args.missingness_threshold,
            "missing_data_strategy": args.missing_data_strategy,
            "missingness_indicators": args.missingness_indicators,
        }
    jobs = build_job_matrix(config)
    selected = select_jobs(args, jobs)
    if not selected:
        raise ValueError("No benchmark jobs matched the requested filters.")

    if args.print_job_matrix:
        print(format_job_matrix(selected))
        return
    if args.print_slurm_array:
        print(format_slurm_array(selected))
        return
    if args.print_slurm_script:
        print(render_slurm_script(config, selected, invoked_script_path=sys.argv[0]))
        return
    if args.write_slurm_script:
        path = write_slurm_script(
            config,
            selected,
            args.write_slurm_script,
            invoked_script_path=sys.argv[0],
        )
        print(path)
        return
    if args.build_report:
        report = build_aggregate_report(get_output_dir(config))
        print(json.dumps(report, indent=2))
        return

    results = [run_job(config, job, dry_run=args.dry_run) for job in selected]
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
