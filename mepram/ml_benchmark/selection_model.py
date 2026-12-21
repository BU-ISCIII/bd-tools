#!/usr/bin/env python3
"""Freeze a validation-only shortlist and prepare its held-out test array."""

from __future__ import annotations

import sys

if __package__ in {None, ""}:
    script_dir = sys.path[0]
    if script_dir.endswith("ml_benchmark"):
        sys.path.pop(0)
        sys.path.insert(0, script_dir.rsplit("/", 1)[0] or ".")

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, auc, precision_recall_curve, roc_curve

from ml_benchmark.config import load_config
from ml_benchmark.jobs import build_job_matrix, format_job_matrix
from ml_benchmark.runner import get_output_dir
from ml_benchmark.slurm import render_slurm_script


REQUIRED_COLUMNS = {
    "job_slug", "target", "task_type", "main_metric", "model",
    "feature_policy", "feature_view", "feature_set", "missing_data_policy",
}


def _prediction_data(row: pd.Series, jobs_dir: Path, split: str):
    job_dir = jobs_dir / str(row["job_slug"])
    summary_path = job_dir / "summary.json"
    predictions_path = job_dir / f"{split}_predictions.csv"
    if not summary_path.is_file() or not predictions_path.is_file():
        raise FileNotFoundError(f"Missing summary or {split} predictions in {job_dir}")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("status") != "completed":
        raise ValueError(f"Selected job is not completed: {row['job_slug']}")
    predictions = pd.read_csv(predictions_path)
    proba_columns = [c for c in predictions if c.startswith("proba_")]
    if not proba_columns or "y_true" not in predictions:
        raise ValueError(f"No probabilities or labels for {row['job_slug']}")
    y_true = predictions["y_true"].astype(str)
    scores = predictions[proba_columns].to_numpy(dtype=float)
    if not np.isfinite(scores).all():
        raise ValueError(f"Nonfinite probabilities for {row['job_slug']}")
    labels = [column.removeprefix("proba_") for column in proba_columns]
    return summary, y_true, labels, scores


def _pr_data(row: pd.Series, jobs_dir: Path, *, split: str = "validation"):
    summary, y_true, labels, scores = _prediction_data(row, jobs_dir, split)
    if row["task_type"] == "binary":
        positive = summary.get("target", {}).get("positive_label")
        positive = str(positive) if positive is not None else sorted(y_true.unique())[-1]
        if positive not in labels:
            raise ValueError(f"Missing proba_{positive} for {row['job_slug']}")
        truth = (y_true == positive).to_numpy(dtype=int)
        if len(np.unique(truth)) != 2:
            raise ValueError(f"PR needs both classes for {row['job_slug']}")
        score = scores[:, labels.index(positive)]
        precision, recall, _ = precision_recall_curve(truth, score)
        return recall, precision, float(average_precision_score(truth, score)), float(truth.mean()), f"positive class {positive}"
    if row["task_type"] != "multiclass":
        raise ValueError(f"Unsupported task type for PR: {row['task_type']}")
    grid = np.linspace(0, 1, 201)
    curves, areas, prevalences = [], [], []
    for index, label in enumerate(labels):
        truth = (y_true == label).to_numpy(dtype=int)
        if len(np.unique(truth)) != 2:
            continue
        precision, recall, _ = precision_recall_curve(truth, scores[:, index])
        curves.append(np.interp(grid, recall[::-1], precision[::-1]))
        areas.append(average_precision_score(truth, scores[:, index]))
        prevalences.append(truth.mean())
    if not curves:
        raise ValueError(f"PR needs observed classes for {row['job_slug']}")
    return grid, np.mean(curves, axis=0), float(np.mean(areas)), float(np.mean(prevalences)), f"macro one-vs-rest ({len(curves)} classes)"


def select_top_models(rankings: pd.DataFrame, top_n: int, jobs_dir: Path | None = None) -> pd.DataFrame:
    """Return up to top_n jobs per target, ranked by pooled OOF average precision."""
    if top_n < 1:
        raise ValueError("--top-n must be a positive integer.")
    missing = REQUIRED_COLUMNS.difference(rankings.columns)
    if missing:
        raise ValueError(f"Rankings CSV is missing columns: {sorted(missing)}")
    if rankings["job_slug"].duplicated().any():
        raise ValueError("Rankings CSV contains duplicate job slugs.")
    if rankings["target"].isna().any():
        raise ValueError("Rankings CSV contains a job without a target.")

    # Never copy test scores into a CV-only selection contract.
    keep = [c for c in rankings if c != "test_evaluated" and not c.startswith("test_")]
    source = rankings[keep].copy()
    source["benchmark_selection_score"] = source.get("selection_score", np.nan)
    source["selection_metric"] = np.where(
        source["task_type"].eq("binary"), "average_precision", "average_precision_ovr_macro"
    )
    scores = []
    for index, row in source.iterrows():
        metric_column = f"validation_{row['selection_metric']}"
        value = pd.to_numeric(row.get(metric_column), errors="coerce")
        if pd.isna(value):
            if jobs_dir is None:
                raise ValueError(f"{metric_column} is missing; provide jobs_dir to calculate it from OOF predictions")
            value = _pr_data(row, jobs_dir)[2]
        source.at[index, metric_column] = value
        scores.append(value)
    source["selection_score"] = scores
    source = source[np.isfinite(source["selection_score"])].copy()
    if source.empty:
        raise ValueError("No jobs have a finite validation average precision.")

    selected = []
    for target, group in source.groupby("target", sort=True):
        ordered = group.sort_values(
            ["selection_score", "job_slug"],
            ascending=[False, True],
            kind="stable",
        ).head(top_n).copy()
        ordered.insert(0, "selection_rank", range(1, len(ordered) + 1))
        selected.append(ordered)
    return pd.concat(selected, ignore_index=True)


def _roc_points(
    row: pd.Series, jobs_dir: Path, *, split: str = "validation"
) -> tuple[np.ndarray, np.ndarray, float, str]:
    summary, y_true, labels, probabilities = _prediction_data(row, jobs_dir, split)

    if row["task_type"] == "binary":
        positive = summary.get("target", {}).get("positive_label")
        if positive is None:
            positive = sorted(y_true.dropna().unique().tolist())[-1]
        positive = str(positive)
        if positive not in labels:
            raise ValueError(f"Missing proba_{positive} for {row['job_slug']}")
        truth = (y_true == positive).astype(int).to_numpy()
        scores = probabilities[:, labels.index(positive)]
        curve_type = f"positive class {positive}"
    else:
        # A single comparable curve per multiclass job: micro-averaged OvR.
        truth = np.column_stack([(y_true == label).to_numpy(dtype=int) for label in labels]).ravel()
        scores = probabilities.ravel()
        curve_type = "micro-average one-vs-rest"
    if len(np.unique(truth)) != 2 or not np.isfinite(scores).all():
        raise ValueError(f"ROC cannot be calculated for {row['job_slug']}")
    fpr, tpr, _ = roc_curve(truth, scores)
    return fpr, tpr, float(auc(fpr, tpr)), curve_type


def plot_selected_rocs(
    selected: pd.DataFrame, output_dir: Path, *, split: str
) -> list[Path]:
    """Overlay ROC curves for a single explicitly named data split."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for target, rows in selected.groupby("target", sort=True):
        fig, ax = plt.subplots(figsize=(10, 7))
        curve_type = None
        for _, row in rows.iterrows():
            fpr, tpr, area, curve_type = _roc_points(
                row, output_dir / "jobs", split=split
            )
            label = (
                f"{int(row['selection_rank'])}. {row['model']} / {row['feature_view']} / "
                f"{row['feature_set']} / {row['missing_data_policy']} (AUC={area:.3f})"
            )
            ax.plot(fpr, tpr, linewidth=1.7, label=label)
        ax.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
        ax.set(xlabel="False positive rate", ylabel="True positive rate",
               title=f"{target}: selected models, {split} ROC\n{curve_type}")
        ax.grid(alpha=0.25)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
        target_dir = output_dir / "reports" / str(target) / "plots" / "selection"
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"selected_models_{split}_roc.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def plot_validation_rocs(selected: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Overlay out-of-fold validation ROC curves, never held-out test curves."""
    return plot_selected_rocs(selected, output_dir, split="validation")


def plot_selected_prs(selected: pd.DataFrame, output_dir: Path, *, split: str) -> list[Path]:
    """Overlay positive-class or macro OvR PR curves for one data split."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    paths = []
    for target, rows in selected.groupby("target", sort=True):
        fig, ax = plt.subplots(figsize=(10, 7))
        curve_type = None
        baselines = []
        for _, row in rows.iterrows():
            recall, precision, ap, baseline, curve_type = _pr_data(
                row, output_dir / "jobs", split=split
            )
            label = (
                f"{int(row['selection_rank'])}. {row['model']} / {row['feature_view']} / "
                f"{row['feature_set']} / {row['missing_data_policy']} (AP={ap:.3f})"
            )
            ax.plot(recall, precision, linewidth=1.7, label=label)
            baselines.append(baseline)
        if baselines and np.allclose(baselines, baselines[0]):
            ax.axhline(baselines[0], linestyle="--", color="gray", linewidth=1,
                       label=f"prevalence baseline ({baselines[0]:.3f})")
        ax.set(xlabel="Recall", ylabel="Precision", xlim=(0, 1), ylim=(0, 1.02),
               title=f"{target}: selected models, {split} PR\n{curve_type}")
        ax.grid(alpha=0.25)
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=8)
        target_dir = output_dir / "reports" / str(target) / "plots" / "selection"
        target_dir.mkdir(parents=True, exist_ok=True)
        path = target_dir / f"selected_models_{split}_pr.png"
        fig.savefig(path, dpi=160, bbox_inches="tight")
        plt.close(fig)
        paths.append(path)
    return paths


def summarize_test_results(config, selection_csv: Path) -> tuple[Path, int, list[Path]]:
    """Report held-out results for the frozen shortlist without re-ranking it."""
    output_dir = get_output_dir(config).resolve()
    if not selection_csv.is_file():
        raise FileNotFoundError(f"Selection CSV does not exist: {selection_csv}")
    selected = pd.read_csv(selection_csv)
    if selected.empty or selected["job_slug"].duplicated().any():
        raise ValueError("Selection CSV is empty or has duplicate jobs.")
    expected_digest = hashlib.sha256(config.path.resolve().read_bytes()).hexdigest()
    if "config_sha256" not in selected or not selected["config_sha256"].eq(expected_digest).all():
        raise ValueError("Selection CSV does not match the current benchmark YAML.")

    from ml_benchmark.reporting import _write_prediction_diagnostics

    rows = []
    tested_rows = []
    artifacts = []
    for _, selected_row in selected.iterrows():
        row = selected_row.to_dict()
        slug = str(row["job_slug"])
        job_dir = output_dir / "jobs" / slug
        summary_path = job_dir / "summary.json"
        predictions_path = job_dir / "test_predictions.csv"
        row["selection_validation_main_metric"] = row.get("validation_main_metric")
        row["test_status"] = "awaiting_test"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("status") != "completed":
                row["test_status"] = str(summary.get("status", "incomplete"))
            elif summary.get("test_evaluated") and summary.get("metrics", {}).get("test"):
                if not predictions_path.is_file():
                    row["test_status"] = "missing_test_predictions"
                else:
                    row["test_status"] = "test_complete"
                    for metric, value in summary.get("metrics", {}).get("validation_cv", {}).items():
                        row[f"validation_{metric}"] = value
                    for metric, value in summary["metrics"]["test"].items():
                        row[f"test_{metric}"] = value
                    test_ap = _pr_data(pd.Series(row), output_dir / "jobs", split="test")[2]
                    row[f"test_{row['selection_metric']}"] = test_ap
                    row["test_selection_score"] = test_ap
                    row["test_minus_selection_score"] = test_ap - float(row["selection_score"])
                    main_metric = row.get("main_metric")
                    row["validation_main_metric"] = row.get(f"validation_{main_metric}")
                    row["test_main_metric"] = row.get(f"test_{main_metric}")
                    if pd.notna(row["validation_main_metric"]) and pd.notna(row["test_main_metric"]):
                        row["test_minus_validation_main_metric"] = (
                            row["test_main_metric"] - row["validation_main_metric"]
                        )
                    predictions = pd.read_csv(predictions_path)
                    artifacts.extend(
                        _write_prediction_diagnostics(
                            summary, "test", predictions, job_report_dir=job_dir / "reports"
                        )
                    )
                    tested_rows.append(row)
        rows.append(row)

    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows)
    csv_path = reports_dir / "selected_models_test_results.csv"
    results.to_csv(csv_path, index=False)
    for target, group in results.groupby("target", sort=True):
        target_dir = reports_dir / str(target) / "metrics"
        target_dir.mkdir(parents=True, exist_ok=True)
        group.to_csv(target_dir / "selected_models_test_results.csv", index=False)
    pd.DataFrame(
        artifacts,
        columns=["job_slug", "target", "model", "feature_view", "feature_set",
                 "split", "artifact_type", "path"],
    ).to_csv(
        reports_dir / "selected_models_test_artifacts.csv", index=False
    )
    tested = pd.DataFrame(tested_rows)
    plots = (
        plot_selected_rocs(tested, output_dir, split="test")
        + plot_selected_prs(tested, output_dir, split="test")
        if not tested.empty else []
    )
    return csv_path, len(tested_rows), plots


def _validate_saved_job(job, summary: dict) -> None:
    if summary.get("status") != "completed":
        raise ValueError(f"Selected job is not completed: {job.slug}")
    for key, spec in [
        ("target", job.target),
        ("feature_policy", job.feature_policy),
        ("feature_view", job.feature_view),
        ("feature_set", job.feature_set),
        ("missing_data_policy", job.missing_data_policy),
    ]:
        expected = asdict(spec) if spec is not None else None
        if summary.get(key) != expected:
            raise ValueError(
                f"Saved {key} for {job.slug} differs from the current YAML; "
                "do not test it as the same combination."
            )


def build_shortlist(config, top_n: int) -> tuple[Path, list[Path]]:
    output_dir = get_output_dir(config).resolve()
    reports_dir = output_dir / "reports"
    rankings_path = reports_dir / "model_rankings.csv"
    manifest_path = reports_dir / "report_manifest.json"
    if not rankings_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("Run _04_build_report.sh to completion before selecting models.")
    if manifest_path.stat().st_mtime < rankings_path.stat().st_mtime:
        raise ValueError("Report manifest is older than rankings; finish/rebuild the report first.")
    rankings = pd.read_csv(rankings_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if len(rankings) != manifest.get("n_jobs"):
        raise ValueError("Report rankings and manifest disagree about the completed-job count.")
    selected = select_top_models(rankings, top_n, output_dir / "jobs")
    config_digest = hashlib.sha256(config.path.resolve().read_bytes()).hexdigest()
    selected.insert(1, "config_sha256", config_digest)
    matrix = {job.slug: job for job in build_job_matrix(config)}
    # Validate all plot inputs before writing the shortlist contract.
    for _, row in selected.iterrows():
        job = matrix.get(str(row["job_slug"]))
        if job is None:
            raise ValueError(f"Selected job is absent from the current YAML: {row['job_slug']}")
        summary_path = output_dir / "jobs" / job.slug / "summary.json"
        _validate_saved_job(job, json.loads(summary_path.read_text(encoding="utf-8")))
        _roc_points(row, output_dir / "jobs")
        _pr_data(row, output_dir / "jobs")
    paths = plot_validation_rocs(selected, output_dir)
    paths += plot_selected_prs(selected, output_dir, split="validation")
    csv_path = reports_dir / "selected_models.csv"
    selected.to_csv(csv_path, index=False)
    return csv_path, paths


def prepare_test_array(config, selection_csv: Path) -> Path:
    """Freeze selected jobs in a dense TSV and generate a test-only Slurm array."""
    output_dir = get_output_dir(config).resolve()
    if not selection_csv.is_file():
        raise FileNotFoundError(f"Selection CSV does not exist: {selection_csv}")
    selected = pd.read_csv(selection_csv)
    if selected.empty or "job_slug" not in selected:
        raise ValueError("Selection CSV has no selected jobs.")
    if selected["job_slug"].duplicated().any():
        raise ValueError("Selection CSV contains duplicate jobs.")
    expected_digest = hashlib.sha256(config.path.resolve().read_bytes()).hexdigest()
    if "config_sha256" not in selected or selected["config_sha256"].nunique() != 1:
        raise ValueError("Selection CSV has no single frozen YAML checksum.")
    if selected["config_sha256"].iloc[0] != expected_digest:
        raise ValueError("Benchmark YAML changed since model selection; rerun or restore selection.")
    matrix = {job.slug: job for job in build_job_matrix(config)}
    jobs = []
    for _, row in selected.iterrows():
        slug = str(row["job_slug"])
        job = matrix.get(slug)
        if job is None:
            raise ValueError(f"Selected job is absent from the current YAML: {slug}")
        fields = {
            "target": job.target.name,
            "model": job.model_name,
            "feature_policy": job.feature_policy.name,
            "feature_view": job.feature_view.name,
            "feature_set": job.feature_set.name,
            "missing_data_policy": job.missing_data_policy.name if job.missing_data_policy else "",
        }
        for column, expected in fields.items():
            actual = str(row[column]) if column in selected and pd.notna(row[column]) else ""
            if column not in selected or actual != expected:
                raise ValueError(f"Selection CSV disagrees with YAML for {slug}: {column}")
        summary_path = output_dir / "jobs" / slug / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing selected job summary: {summary_path}")
        _validate_saved_job(job, json.loads(summary_path.read_text(encoding="utf-8")))
        jobs.append(job)

    selection_bytes = selection_csv.read_bytes()
    digest = hashlib.sha256(selection_bytes).hexdigest()[:12]
    matrix_path = output_dir / "reports" / f"selected_models_test_{digest}.tsv"
    script_path = output_dir.parent / f"ml_benchmark_selected_test_{digest}.sbatch"
    frozen_selection_path = script_path.with_suffix(".csv")
    if frozen_selection_path.exists() and frozen_selection_path.read_bytes() != selection_bytes:
        raise ValueError(f"Refusing to overwrite a different frozen shortlist: {frozen_selection_path}")
    frozen_selection_path.write_bytes(selection_bytes)
    matrix_text = format_job_matrix(jobs) + "\n"
    if matrix_path.exists() and matrix_path.read_text(encoding="utf-8") != matrix_text:
        raise ValueError(f"Refusing to overwrite a different frozen matrix: {matrix_path}")
    matrix_path.write_text(matrix_text, encoding="utf-8")
    script = render_slurm_script(
        config, jobs,
        invoked_script_path=Path(__file__).with_name("run_benchmark.py"),
        dense_array=True,
        job_matrix_file=matrix_path,
        evaluate_test=True,
    )
    # Slurm tasks must not silently run with a YAML revised after selection.
    # Check the same path passed to the runner, including if it is a symlink.
    config_path = config.path.absolute()
    config_digest = hashlib.sha256(config_path.read_bytes()).hexdigest()
    guard = (
        f'if [[ "$(sha256sum "{config_path}" | cut -c1-64)" != "{config_digest}" ]]; then\n'
        '  echo "ERROR: benchmark YAML changed after test-array preparation" >&2\n'
        '  exit 1\n'
        'fi\n'
    )
    script = script.replace("set -euo pipefail\n", "set -euo pipefail\n\n" + guard, 1)
    # Keep the runtime dependency in the frozen script itself.  The launcher
    # must not patch the file after this point, otherwise the next invocation
    # sees a different frozen script and rejects it as inconsistent.
    resolved_source = Path(__file__).resolve()
    workspace_root = next(
        (
            parent
            for parent in resolved_source.parents
            if (parent / "DOC" / "bd-tools").is_dir()
        ),
        None,
    )
    if workspace_root is None:
        raise RuntimeError("Could not locate workspace DOC/bd-tools source root")
    mepram_source_root = workspace_root / "DOC" / "bd-tools"
    script = script.replace(
        "set -euo pipefail\n",
        f"set -euo pipefail\n\nexport PYTHONPATH=\"{mepram_source_root}:${{PYTHONPATH:-}}\"\n",
        1,
    )
    if script_path.exists() and script_path.read_text(encoding="utf-8") != script:
        raise ValueError(f"Refusing to overwrite a different frozen test script: {script_path}")
    script_path.write_text(script, encoding="utf-8")
    return script_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--top-n", type=int, default=15)
    parser.add_argument("--prepare-test", action="store_true")
    parser.add_argument("--summarize-test", action="store_true")
    parser.add_argument("--selection-csv", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    output_dir = get_output_dir(config).resolve()
    if args.prepare_test and args.summarize_test:
        parser.error("--prepare-test and --summarize-test are mutually exclusive")
    if args.prepare_test:
        selection_csv = args.selection_csv or output_dir / "reports" / "selected_models.csv"
        print(prepare_test_array(config, selection_csv.resolve()))
    elif args.summarize_test:
        selection_csv = args.selection_csv or output_dir / "reports" / "selected_models.csv"
        path, n_tested, plots = summarize_test_results(config, selection_csv.resolve())
        print(f"Test results: {path} ({n_tested} evaluated jobs)")
        for plot in plots:
            print(f"Test {plot.stem.rsplit('_', 1)[-1].upper()}: {plot}")
    else:
        csv_path, plots = build_shortlist(config, args.top_n)
        print(f"Selected models: {csv_path}")
        for plot in plots:
            print(f"Validation {plot.stem.rsplit('_', 1)[-1].upper()}: {plot}")


if __name__ == "__main__":
    main()
