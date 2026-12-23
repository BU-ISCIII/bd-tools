#!/usr/bin/env python3
"""Collect RFECV, SHAP, candidate-feature and row-level error reports."""
import argparse
from pathlib import Path

import pandas as pd


def _copy_if_present(source, destination):
    if source.is_file():
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source.read_bytes())


def evaluate(evaluation_dir, report_dir):
    report_dir.mkdir(parents=True, exist_ok=True)
    shap_rows = []
    for run_dir in sorted((evaluation_dir / "01-evaluation").glob("all__*")):
        if not run_dir.is_dir():
            continue
        target = run_dir.name.split("__", 1)[1]
        for filename in ("summary.json", "metrics.json", "run_config.json"):
            _copy_if_present(run_dir / filename, report_dir / target / filename)
        for filename in ("rfecv_history.json", "optimization_summary.json"):
            _copy_if_present(run_dir / "predictions" / filename, report_dir / target / filename)
        for split in ("shap_development", "shap_validation", "shap_test"):
            importance = run_dir / "predictions" / "shap" / split / "shap_importance.csv"
            if importance.is_file():
                frame = pd.read_csv(importance)
                frame.insert(0, "target", target)
                frame.insert(1, "split", split)
                shap_rows.append(frame)
        predictions = run_dir / "predictions" / "test_predictions.csv"
        if predictions.is_file():
            errors = pd.read_csv(predictions)
            if {"target", "prediction"}.issubset(errors.columns):
                errors["absolute_error"] = (errors["target"] - errors["prediction"]).abs()
                errors.sort_values("absolute_error", ascending=False).to_csv(
                    report_dir / target / "test_error_analysis.csv", index=False
                )
    if shap_rows:
        pd.concat(shap_rows, ignore_index=True).to_csv(report_dir / "shap_importance_all.csv", index=False)
    (report_dir / "README.txt").write_text(
        "Final pooled evaluation reports: RFECV histories, Optuna summaries, SHAP importance, "
        "candidate-feature inputs and ranked test errors.\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.evaluation_dir.resolve(), args.report_dir.resolve())
    print(f"Wrote final evaluation reports to {args.report_dir.resolve()}")


if __name__ == "__main__":
    main()
