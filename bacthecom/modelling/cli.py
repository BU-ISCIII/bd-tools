"""Unified command line interface for preparing, training and predicting."""
from __future__ import annotations

import argparse
from pathlib import Path


def build_parser():
    parser = argparse.ArgumentParser(
        prog="bacthecom-modelling",
        description="Prepare benchmark training, generate HPC launchers, train models, or predict.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    prepare = commands.add_parser("prepare", help="Create training config and launchers from a benchmark export")
    prepare.add_argument(
        "--benchmark-export", required=True, type=Path,
        help="selected_runs.json or its containing export directory",
    )
    prepare.add_argument(
        "--group-columns", nargs="+", default=["record_id"],
        help="Patient identifier columns (default: record_id)",
    )
    prepare.add_argument("--hpc-config", type=Path, help="Optional Slurm resource config override")

    hpc = commands.add_parser("hpc", help="Generate Slurm launchers from training and HPC configs")
    hpc.add_argument("--config", required=True, type=Path, help="Training config JSON")
    hpc.add_argument("--hpc-config", required=True, type=Path, help="Slurm resource config JSON")

    train = commands.add_parser("train", help="Validate or train configured benchmark-selected runs")
    train.add_argument("--config", required=True, type=Path, help="Training config JSON")
    train.add_argument("--run", help="Train or validate only this configured run")
    train.add_argument("--validate-only", action="store_true", help="Run preflight checks without fitting models")

    predict = commands.add_parser("predict", help="Predict with a completed full-data model")
    predict.add_argument("--run-dir", required=True, type=Path, help="Completed run directory")
    predict.add_argument("--data", required=True, type=Path, help="Input CSV")
    predict.add_argument("--output", required=True, type=Path, help="Prediction CSV output")
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "prepare":
        from .prepare_from_benchmark import prepare

        prepare(args.benchmark_export, args.group_columns, args.hpc_config)
    elif args.command == "hpc":
        from .prepare_hpc import generate

        generate(args.config, args.hpc_config)
    elif args.command == "train":
        from .training import run

        run(args.config, args.run, args.validate_only)
    elif args.command == "predict":
        from .inference import predict

        predict(args.run_dir, args.data, args.output)
    else:  # pragma: no cover - argparse enforces the subcommand set.
        parser.error(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
