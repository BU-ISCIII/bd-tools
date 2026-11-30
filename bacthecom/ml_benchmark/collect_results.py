#!/usr/bin/env python3
"""Collect matrix job summaries and rank within comparable hospital/target groups."""
import sys

if sys.path and sys.path[0].endswith("ml_benchmark"):
    script_dir = sys.path.pop(0)
    sys.path.insert(0, script_dir.rsplit("/", 1)[0] or ".")

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from ml_benchmark.run_paths import resolve_output_path

GROUP = ["hospital", "target", "target_mode", "main_metric"]
LOWER_IS_BETTER = {"log_loss", "brier_score", "brier_score_loss", "mse", "rmse", "mae"}


def select_top_models(table, top_n=3, group_columns=None):
    """Select top baseline rows plus the best oversampling row per group."""
    group_columns = list(group_columns or GROUP)
    ordered = table.sort_values(
        group_columns + ["validation_rank", "global_index"], kind="stable"
    )
    if "oversampling" not in ordered.columns:
        return ordered.groupby(group_columns, dropna=False, sort=False).head(top_n).copy()
    baseline = ordered.loc[ordered["oversampling"].astype(str).str.casefold().eq("none")]
    baseline = baseline.groupby(group_columns, dropna=False, sort=False).head(top_n).copy()
    baseline["selection_type"] = "no_oversampling"
    sampled = ordered.loc[~ordered["oversampling"].astype(str).str.casefold().eq("none")]
    sampled = sampled.groupby(group_columns, dropna=False, sort=False).head(1).copy()
    sampled["selection_type"] = "best_oversampling"
    selected = pd.concat([baseline, sampled], ignore_index=True)
    selected["_selection_order"] = selected["selection_type"].map(
        {"no_oversampling": 0, "best_oversampling": 1}
    )
    selected = selected.sort_values(
        group_columns + ["_selection_order", "validation_rank", "global_index"],
        kind="stable",
    )
    selected["export_rank"] = selected.groupby(group_columns, dropna=False, sort=False).cumcount() + 1
    return selected.drop(columns="_selection_order")


def resolve_run(args):
    if args.run_dir:
        path = Path(args.run_dir).expanduser()
    else:
        master = yaml.safe_load(args.master.read_text())
        value = master.get("output_dir")
        if not value:
            raise ValueError("Pass RUN_FOLDER or set output_dir in the master YAML.")
        path = resolve_output_path(value, args.analysis_dir)
    if not path.is_absolute():
        path = args.analysis_dir / path
    if path.name == "results" and (path.parent / "job_matrix.csv").is_file():
        path = path.parent
    return path.resolve()


def add_run_arguments(parser):
    package = Path(__file__).resolve().parent
    parser.add_argument("run_dir", nargs="?", help="Prepared run folder (relative to analysis directory).")
    parser.add_argument("--analysis-dir", type=Path, default=package.parents[3] / "ANALYSIS/03-ML_BENCHMARK")
    parser.add_argument("--master", type=Path, default=package / "config/bacthecom.yml")


def _collect_entry(entry, jobs_dir):
    """Read and normalize one summary without touching shared pandas state."""
    path = jobs_dir / entry["combination_name"] / "summary.json"
    row = dict(
        entry,
        status="missing",
        settings_status="unknown",
        summary_path=str(path),
        main_metric="",
        target_mode="conditional_stage"
        if entry["task_type"] == "conditional_binary"
        else "direct",
    )
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(summary, dict) or not isinstance(summary.get("metrics", {}), dict):
            raise ValueError("Invalid summary structure")
    except FileNotFoundError:
        summary = None
    except (ValueError, OSError) as exc:
        row.update(status="invalid_summary", collection_error=str(exc))
        return row

    if summary is None:
        return row

    target = summary.get("target", {})
    row["status"] = summary.get("status", "unknown")
    policy = summary.get("feature_policy", {})
    row["effective_imputation_method"] = policy.get("impute_numeric")
    row["effective_max_feature_missing_fraction"] = policy.get("max_feature_missing_fraction")
    if "impute_numeric" in policy and "max_feature_missing_fraction" in policy:
        threshold_field = (
            "missingness_threshold"
            if "missingness_threshold" in entry
            else "max_feature_missing_fraction"
            if "max_feature_missing_fraction" in entry
            else None
        )
        if threshold_field:
            raw_threshold = str(entry[threshold_field]).strip().lower()
            expected_threshold = None if raw_threshold in {"", "none", "null", "nan"} else float(raw_threshold)
        else:
            expected_threshold = .5 if str(entry["drop50"]).lower() == "yes" else None
        row["settings_status"] = (
            "matched"
            if policy["impute_numeric"] == entry["imputation_method"]
            and policy["max_feature_missing_fraction"] == expected_threshold
            else "mismatch"
        )
    row["main_metric"] = summary.get("main_metric") or target.get("main_metric") or ""
    row["target_type"] = target.get("task_type", entry["task_type"])
    task_type = target.get("configured_task_type", target.get("task_type", entry["task_type"]))
    row["target_mode"] = "conditional_stage" if task_type == "conditional_binary" else "direct"
    for key in ("n_rows", "train_rows", "test_rows", "n_features", "leave_one_cohort_out_status"):
        row[key] = summary.get(key)
    training_diagnostics = next(
        (item for item in summary.get("diagnostics", []) if item.get("name") == "training"),
        {},
    )
    diagnostic_metadata = training_diagnostics.get("metadata", {})
    row["feature_view_selected_columns"] = diagnostic_metadata.get("feature_view_selected_columns")
    row["numeric_columns"] = diagnostic_metadata.get("numeric_columns")
    row["categorical_columns"] = diagnostic_metadata.get("categorical_columns")
    row["dropped_missing_target_rows"] = diagnostic_metadata.get("dropped_missing_target_rows")
    row["preprocessing_audit_path"] = str(path.parent / "feature_filtering_audit.csv")
    for split, metrics in summary.get("metrics", {}).items():
        prefix = "validation" if split == "validation_cv" else split
        for metric, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                row[prefix + "_" + metric] = value
    for split in ("validation", "test", "validation_leave_one_cohort_out"):
        row[split + "_main_metric"] = row.get(split + "_" + row["main_metric"])
    return row


def collect(run_dir, progress_every=100, workers=1):
    started = time.monotonic()
    run_dir = Path(run_dir).resolve()
    matrix_path = run_dir / "job_matrix.csv"
    if not matrix_path.is_file():
        raise FileNotFoundError(f"Run folder has no job_matrix.csv: {run_dir}")
    matrix = pd.read_csv(run_dir / "job_matrix.csv", keep_default_na=False)
    # Migrate early autoencoder matrices that predate stable combination names.
    if "combination_name" not in matrix.columns and {
        "baseline_global_index", "strategy", "latent", "corruption"
    }.issubset(matrix.columns):
        def legacy_name(row):
            parts = [
                "ae", row["target"], row["model"], row["feature_view"],
                row["feature_set"], row.get("oversampling", "none"),
                row["strategy"], f"latent_{row['latent']}",
                f"corruption_{row['corruption']}",
                f"baseline_{int(row['baseline_global_index'])}",
            ]
            return "__".join(
                "".join(char if char.isalnum() or char in "._-" else "_" for char in str(part))
                for part in parts
            )
        matrix["combination_name"] = matrix.apply(legacy_name, axis=1)
    required = {"combination_name", "task_type", "drop50", "imputation_method"}
    missing = required.difference(matrix.columns)
    if missing:
        raise ValueError(f"Job matrix lacks required columns: {sorted(missing)}")
    # New matrices carry an explicit scenario label; derive it for legacy
    # matrices so collection remains backwards compatible.
    if "missingness_scenario" not in matrix:
        matrix["missingness_scenario"] = np.where(
            matrix["drop50"].astype(str).str.casefold().eq("yes"), "drop50", "no_feature_drop"
        )
    if matrix["combination_name"].duplicated().any():
        raise ValueError("Duplicate combination_name in job matrix")
    # The prepared run owns its results, even when copied from another machine.
    jobs_dir = run_dir / "results/jobs"
    print(
        "Collecting {} jobs from {} using {} summary reader(s)".format(
            len(matrix), jobs_dir, workers
        ),
        flush=True,
    )
    entries = matrix.to_dict("records")
    if workers < 1:
        raise ValueError("workers must be positive")
    reader = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None
    try:
        row_iter = (
            reader.map(_collect_entry, entries, [jobs_dir] * len(entries))
            if reader
            else (_collect_entry(entry, jobs_dir) for entry in entries)
        )
        rows = []
        for position, row in enumerate(row_iter, start=1):
            rows.append(row)
            if position % progress_every == 0 or position == len(matrix):
                print("  processed {}/{} jobs".format(position, len(matrix)), flush=True)
    finally:
        if reader:
            reader.shutdown(wait=True)
        if position % progress_every == 0 or position == len(matrix):
            print("  processed {}/{} jobs".format(position, len(matrix)), flush=True)
    table = pd.DataFrame(rows)
    for split in ("validation", "test", "validation_leave_one_cohort_out"):
        score = split + "_main_metric"
        if score not in table:
            table[score] = np.nan
        table[score] = pd.to_numeric(table[score], errors="coerce").replace([np.inf, -np.inf], np.nan)
        table[split + "_rank"] = np.nan
    table["validation_relative_score"] = np.nan
    for _, group in table.groupby(GROUP, dropna=False):
        completed = group[(group.status == "completed") & (group.settings_status == "matched")]
        ascending = group.iloc[0].main_metric in LOWER_IS_BETTER
        for split in ("validation", "test", "validation_leave_one_cohort_out"):
            values = completed[split + "_main_metric"].dropna()
            table.loc[values.index, split + "_rank"] = values.rank(method="min", ascending=ascending)
            if split == "validation" and len(values) > 1:
                # Average ties: all tied scores receive 0.5, not a perfect score.
                relative = 1 - (values.rank(method="average", ascending=ascending) - 1) / (len(values) - 1)
                table.loc[values.index, "validation_relative_score"] = relative
    table["test_minus_validation_main_metric"] = table.test_main_metric - table.validation_main_metric
    table = table.sort_values(GROUP + ["validation_rank", "global_index"], na_position="last")
    reports = run_dir / "results/reports"
    reports.mkdir(parents=True, exist_ok=True)
    # Write each report atomically: an interrupted collection must not leave a
    # plausible-looking but truncated CSV for the export step to consume.
    def write_csv_atomic(frame, destination):
        temporary = destination.with_suffix(destination.suffix + ".tmp")
        frame.to_csv(temporary, index=False)
        temporary.replace(destination)

    write_csv_atomic(table, reports / "model_rankings.csv")
    coverage = table.groupby(["hospital", "target", "status", "settings_status"], dropna=False).size().rename("jobs").reset_index()
    write_csv_atomic(coverage, reports / "job_coverage.csv")
    eligible = table[(table.status == "completed") & table.validation_rank.notna()]
    top_models = select_top_models(eligible, top_n=3, group_columns=GROUP)
    write_csv_atomic(top_models, reports / "best_models.csv")
    # Equal weight for each available hospital/target stratum, after averaging
    # combinations within it. Keep coverage visible for incomplete matrices.
    summaries = []
    for factor in ("model", "imputation_method", "missingness_scenario", "feature_view"):
        strata = eligible.groupby(GROUP + [factor], dropna=False).agg(
            mean_relative_score=("validation_relative_score", "mean"), jobs=("global_index", "size")
        ).reset_index()
        overall = strata.groupby(factor, dropna=False).agg(
            mean_relative_score=("mean_relative_score", "mean"),
            strata=("mean_relative_score", "count"), completed_jobs=("jobs", "sum")
        ).reset_index().rename(columns={factor: "method"})
        overall["factor"] = factor
        overall["available_strata"] = eligible.groupby(GROUP, dropna=False).ngroups
        summaries.append(overall)
    methods = pd.concat(summaries, ignore_index=True)
    write_csv_atomic(
        methods.sort_values(["factor", "mean_relative_score"], ascending=[True, False]),
        reports / "method_rankings.csv",
    )
    manifest = {"matrix_jobs": len(table), "status_counts": table.status.value_counts().to_dict(),
                "settings_counts": table.settings_status.value_counts().to_dict(),
                "settings_note": "Only completed jobs whose recorded preprocessing matches the matrix settings are ranked. Mismatched and unverified jobs retain all metrics in the CSV.",
                "ranked_jobs": len(eligible), "ranking": "Validation main metric within hospital, target, target mode and metric; ties share rank.",
                "overall": "Mean relative validation rank; each available hospital/target stratum has equal weight. Higher is better. Descriptive, not a paired significance test.",
                "target_note": "Conditional-target scores describe early death among 30-day deaths; they are not an end-to-end cascade prediction. Different targets and hospitals have different populations/prevalence.",
                "hospital_note": "all denotes pooled-cohort training/evaluation; RS/RYC/VH denote separately trained hospital subsets.",
                "selection_note": "Up to three best models are selected per hospital/target/mode/metric group by validation rank, with ties ordered by global job index. Test metrics are descriptive; selecting repeatedly on them would compromise the holdout."}
    manifest["elapsed_seconds"] = round(time.monotonic() - started, 3)
    manifest_path = reports / "collection_manifest.json"
    temporary_manifest = manifest_path.with_suffix(manifest_path.suffix + ".tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    temporary_manifest.replace(manifest_path)
    print("Collected {} jobs ({} ranked): {}".format(len(table), len(eligible), reports / "model_rankings.csv"))
    print("Collection time: {:.1f}s".format(manifest["elapsed_seconds"]))
    print("Job status: " + json.dumps(manifest["status_counts"]))
    print("Preprocessing settings: " + json.dumps(manifest["settings_counts"]))
    return table, reports


def compare_autoencoder(baseline_run, autoencoder_run, baseline_table=None):
    """Combine both benchmark families and compare each AE variant to its source job."""
    baseline_run = Path(baseline_run).resolve()
    autoencoder_run = Path(autoencoder_run).resolve()
    baseline_rankings = baseline_table if baseline_table is not None else pd.read_csv(
        baseline_run / "results/reports/model_rankings.csv"
    )
    ae_rankings_path = autoencoder_run / "results/reports/model_rankings.csv"
    if not ae_rankings_path.is_file():
        raise FileNotFoundError(f"Autoencoder rankings not found: {ae_rankings_path}")
    ae_rankings = pd.read_csv(ae_rankings_path)
    baseline_rankings = baseline_rankings.copy()
    ae_rankings = ae_rankings.copy()
    baseline_rankings.insert(0, "benchmark_type", "baseline")
    ae_rankings.insert(0, "benchmark_type", "autoencoder")
    combined = pd.concat([baseline_rankings, ae_rankings], ignore_index=True, sort=False)
    reports = baseline_run / "results/reports"
    combined.to_csv(reports / "model_rankings_with_autoencoder.csv", index=False)

    if "baseline_global_index" not in ae_rankings.columns:
        raise ValueError("Autoencoder matrix must record baseline_global_index")
    base = baseline_rankings.rename(columns={
        column: f"baseline_{column}"
        for column in baseline_rankings.columns
        if column not in {"benchmark_type", "global_index"}
    })
    comparison = ae_rankings.merge(
        base,
        left_on="baseline_global_index",
        right_on="global_index",
        how="left",
        suffixes=("_autoencoder", "_baseline"),
    )
    for split in ("validation", "test"):
        ae_column = f"{split}_main_metric"
        base_column = f"baseline_{split}_main_metric"
        if ae_column in comparison and base_column in comparison:
            comparison[f"{split}_metric_delta_autoencoder_minus_baseline"] = (
                comparison[ae_column] - comparison[base_column]
            )
    comparison.to_csv(reports / "autoencoder_comparison.csv", index=False)
    return combined, comparison


def resolve_autoencoder_run(baseline_run):
    """Find the paired AE run derived from the supplied baseline folder.

    The preferred convention changes ``01-output`` to ``02-output`` and adds
    ``_autoencoder``. Older suffix and sibling names remain supported.
    """
    baseline_run = Path(baseline_run).resolve()
    baseline_name = baseline_run.name
    derived_name = baseline_name.replace("01-output", "02-output", 1) + "_autoencoder"
    candidates = [
        baseline_run.parent / derived_name,
        Path(str(baseline_run) + "_autoencoder"),
        baseline_run.parent / "02-output_ml_benchmark_autoencoder",
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    return candidates[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_run_arguments(parser)
    parser.add_argument(
        "--progress-every",
        type=int,
        default=100,
        help="Print collection progress every N jobs (default: 25).",
    )
    parser.add_argument(
        "--include-autoencoder", action="store_true",
        help="Also collect the sibling autoencoder run and write comparison reports.",
    )
    default_workers = int(os.environ.get("COLLECT_WORKERS", os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    parser.add_argument(
        "--workers", type=int, default=default_workers,
        help="Parallel summary readers; defaults to SLURM_CPUS_PER_TASK or 1.",
    )
    args = parser.parse_args()
    if args.progress_every <= 0:
        parser.error("--progress-every must be positive")
    if args.workers <= 0:
        parser.error("--workers must be positive")
    run_dir = resolve_run(args)
    table, _ = collect(run_dir, progress_every=args.progress_every, workers=args.workers)
    if args.include_autoencoder:
        autoencoder_run = resolve_autoencoder_run(run_dir)
        if not autoencoder_run.is_dir():
            print(f"Autoencoder run not found; baseline reports collected only: {autoencoder_run}")
        else:
            collect(autoencoder_run, progress_every=args.progress_every, workers=args.workers)
            compare_autoencoder(run_dir, autoencoder_run, baseline_table=table)
            print(f"Compared baseline and autoencoder reports in {run_dir / 'results/reports'}")


if __name__ == "__main__":
    main()
