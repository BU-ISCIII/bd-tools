#!/usr/bin/env python3
"""Export top validation-ranked benchmark settings for the training handoff."""

from __future__ import annotations

import sys

# Avoid shadowing the standard-library types module when invoked as a script.
if __package__ in {None, ""} and sys.path[0].endswith("ml_benchmark"):
    script_dir = sys.path.pop(0)
    sys.path.insert(0, script_dir.rsplit("/", 1)[0] or ".")

import argparse
import copy
import hashlib
import json
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import yaml
from ml_benchmark.run_paths import resolve_output_path


def resolve_run(run_dir: str | None, analysis_dir: Path, master: Path) -> Path:
    if run_dir:
        path = Path(run_dir).expanduser()
    else:
        config = yaml.safe_load(master.read_text(encoding="utf-8")) or {}
        value = (config.get("data") or {}).get("output_dir") or config.get("output_dir")
        if not value:
            raise ValueError("Pass RUN_FOLDER or set output_dir in the master YAML.")
        path = resolve_output_path(value, analysis_dir)
    if not path.is_absolute():
        path = analysis_dir / path
    if path.name == "results" and (path.parent / "job_matrix.csv").is_file():
        path = path.parent
    return path.resolve()


def training_runs(run_dir: Path, selected: pd.DataFrame) -> list[dict]:
    """Snapshot effective job settings, including matrix CLI overrides."""

    def missingness_threshold(entry: dict) -> float | None:
        # Newer matrices record the actual threshold (for example drop80).
        # Keep compatibility with older matrices that only had drop50.
        value = entry.get("max_feature_missing_fraction")
        if value is not None and str(value).strip().casefold() not in {"", "none", "nan"}:
            return float(value)
        return .5 if str(entry.get("drop50", "")).casefold() == "yes" else None

    matrix = pd.read_csv(run_dir / "job_matrix.csv", keep_default_na=False)
    if matrix["global_index"].duplicated().any():
        raise ValueError("Duplicate global_index in job matrix")
    matrix = matrix.set_index("global_index")
    runs = []
    for row in selected.to_dict("records"):
        entry = matrix.loc[int(row["global_index"])].to_dict()
        if entry["combination_name"] != row["combination_name"]:
            raise ValueError("Ranking and matrix combination names disagree")
        summary_path = run_dir / "results/jobs" / entry["combination_name"] / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        config_path = (run_dir / entry["config"]).resolve()
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        effective = copy.deepcopy(config)
        threshold = missingness_threshold(entry)
        effective.setdefault("data", {}).update(
            input_csv=entry["input_csv"], hospital_filter=entry["hospital"])
        for policy in effective.get("feature_policies", {}).values():
            policy.update(impute_numeric=entry["imputation_method"],
                          max_feature_missing_fraction=threshold)
        for key in ("target", "model", "feature_policy", "feature_view", "feature_set"):
            if key not in summary:
                raise ValueError(f"Missing effective {key} in {summary_path}")
        if summary["status"] != "completed" or summary["model"] != entry["model"]:
            raise ValueError(f"Stale or inconsistent summary: {summary_path}")
        policy = summary["feature_policy"]
        if (policy["impute_numeric"] != entry["imputation_method"] or
                policy.get("max_feature_missing_fraction") != threshold):
            raise ValueError(f"Preprocessing settings do not match matrix: {summary_path}")
        runs.append({
            "name": entry["combination_name"], "mode": "TARGET",
            "target": summary["target"], "hospital": entry["hospital"],
            "algorithm": summary["model"],
            "oversampling": entry.get("oversampling", summary.get("oversampling", "none")),
            "seed": effective.get("split", {}).get("random_state", 42),
            "data": effective["data"],
            "feature_policy": policy, "feature_view": summary["feature_view"],
            "feature_set": summary["feature_set"],
            "model_parameter_overrides": summary.get("tuning", {}).get("best_params", {}),
            "benchmark_config": effective,
            "selection": {"rank": int(row["export_rank"]),
                          "type": row["selection_type"],
                          "metric": row["main_metric"],
                          "validation_score": float(row["validation_main_metric"])},
            "source": {"global_index": int(row["global_index"]),
                       "matrix_row": entry, "summary_path": str(summary_path),
                       "config_path": str(config_path),
                       "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest()},
        })
    return runs


def _filter_values(table: pd.DataFrame, column: str, values: list[str] | None) -> pd.Series:
    """Return a case-insensitive filter mask, or all rows when values is null."""
    if values is None:
        return pd.Series(True, index=table.index)
    wanted = {str(value).casefold() for value in values}
    return table[column].astype(str).str.casefold().isin(wanted)


def export(
    run_dir: Path,
    top_n: int = 3,
    training_dir: Path | None = None,
    targets: list[str] | None = None,
    hospitals: list[str] | None = None,
    cohort_hospitals: list[str] | None = None,
    include_pooled_cohort: bool = False,
    rfecv_step_fraction: float | None = None,
    perform_rfecv: bool | str = "nested",
) -> Path:
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    if perform_rfecv is True:
        perform_rfecv = "nested"
    elif perform_rfecv not in (False, "grouped", "nested"):
        raise ValueError("perform_rfecv must be false, 'grouped', or 'nested'")
    rankings_path = run_dir / "results/reports/model_rankings.csv"
    if not rankings_path.is_file():
        raise FileNotFoundError(f"Run collection first; missing {rankings_path}")
    table = pd.read_csv(rankings_path)
    required = {
        "hospital", "target", "target_mode", "status", "settings_status",
        "validation_rank", "validation_main_metric", "global_index", "combination_name",
        "main_metric", "summary_path", "oversampling",
    }
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Ranking table lacks required columns: {sorted(missing)}")

    eligible = table.loc[
        table["target_mode"].eq("direct")
        & table["status"].eq("completed")
        & table["settings_status"].eq("matched")
    ].copy()
    eligible["validation_rank"] = pd.to_numeric(eligible["validation_rank"], errors="coerce")
    eligible["validation_main_metric"] = pd.to_numeric(
        eligible["validation_main_metric"], errors="coerce"
    )
    eligible = eligible.dropna(subset=["validation_rank", "validation_main_metric"])
    requested_groups = []
    if targets is not None:
        requested_groups.append(f"targets={targets}")
        eligible = eligible.loc[_filter_values(eligible, "target", targets)]
    if hospitals is not None:
        requested_groups.append(f"hospitals={hospitals}")
        eligible = eligible.loc[_filter_values(eligible, "hospital", hospitals)]
    if cohort_hospitals is not None:
        cohort_hospitals = [str(value).strip() for value in cohort_hospitals if str(value).strip()]
        if not cohort_hospitals:
            raise ValueError("cohort_hospitals must contain at least one hospital")
    if rfecv_step_fraction is not None and not 0 < float(rfecv_step_fraction) < 1:
        raise ValueError("rfecv_step_fraction must be between 0 and 1")
    eligible = eligible.sort_values(
        ["hospital", "target", "validation_rank", "global_index"],
        kind="stable",
    )
    groups = ["hospital", "target"]
    # Keep the requested top-N baseline configurations separate from the
    # oversampling comparison. This guarantees that a strong SMOTENC run is
    # exported even when it is not in the overall top-N.
    no_oversampling = eligible.loc[eligible["oversampling"].astype(str).str.casefold().eq("none")].copy()
    selected_base = no_oversampling.groupby(groups, sort=True, group_keys=False).head(top_n).copy()
    selected_base["selection_type"] = "no_oversampling"
    oversampled = eligible.loc[~eligible["oversampling"].astype(str).str.casefold().eq("none")].copy()
    selected_oversampling = oversampled.groupby(groups, sort=True, group_keys=False).head(1).copy()
    selected_oversampling["selection_type"] = "best_oversampling"
    selected = pd.concat([selected_base, selected_oversampling], ignore_index=True)
    if include_pooled_cohort:
        pooled = table.loc[
            table["target_mode"].eq("direct")
            & table["hospital"].astype(str).str.casefold().eq("all")
            & table["status"].eq("completed")
            & table["settings_status"].eq("matched")
        ].copy()
        if targets is not None:
            pooled = pooled.loc[_filter_values(pooled, "target", targets)]
        pooled["validation_rank"] = pd.to_numeric(pooled["validation_rank"], errors="coerce")
        pooled["validation_main_metric"] = pd.to_numeric(pooled["validation_main_metric"], errors="coerce")
        pooled = pooled.dropna(subset=["validation_rank", "validation_main_metric"])
        pooled = pooled.sort_values(["hospital", "target", "validation_rank", "global_index"], kind="stable")
        pooled_none = pooled.loc[pooled["oversampling"].astype(str).str.casefold().eq("none")].groupby(
            ["hospital", "target"], sort=True, group_keys=False
        ).head(top_n).copy()
        pooled_none["selection_type"] = "no_oversampling"
        pooled_over = pooled.loc[~pooled["oversampling"].astype(str).str.casefold().eq("none")].groupby(
            ["hospital", "target"], sort=True, group_keys=False
        ).head(1).copy()
        pooled_over["selection_type"] = "best_oversampling"
        selected = pd.concat([selected, pooled_none, pooled_over], ignore_index=True)
    selected["_selection_order"] = selected["selection_type"].map(
        {"no_oversampling": 0, "best_oversampling": 1}
    )
    selected = selected.sort_values(
        groups + ["_selection_order", "validation_rank", "global_index"], kind="stable"
    )
    selected["export_rank"] = selected.groupby(groups, sort=False).cumcount() + 1
    selected = selected.drop(columns="_selection_order")

    if selected.empty:
        suffix = f" for {', '.join(requested_groups)}" if requested_groups else ""
        raise ValueError(
            "No completed, settings-matched runs with valid validation scores to export" + suffix
        )
    if eligible.groupby(["hospital", "target"])["main_metric"].nunique().gt(1).any():
        raise ValueError("Cannot compare different ranking metrics within a hospital/target")
    runs = training_runs(run_dir, selected)
    stamp = datetime.now(ZoneInfo("Europe/Madrid")).strftime("%Y%m%d")
    training_dir = training_dir or run_dir.parent.parent / "04-TRAINING"
    training_dir.mkdir(parents=True, exist_ok=True)
    # Count both the established ANALYSIS_01 names and the new ANALYSIS1 form.
    numbers = [int(match[1]) for path in training_dir.iterdir()
               if path.is_dir()
               and (match := re.fullmatch(r"\d{8}_ANALYSIS_?(\d+)(?:_.*)?", path.name))]
    analysis_number = max(numbers, default=0) + 1
    export_dir = training_dir / f"{stamp}_ANALYSIS_{analysis_number:02d}_top{top_n}_{run_dir.name}"
    export_dir.mkdir(exist_ok=False)
    selected.to_csv(export_dir / "selected_models.csv", index=False)

    (export_dir / "selected_runs.json").write_text(json.dumps({
        "schema_version": 1,
        "kind": "bacthecom_benchmark_training_handoff",
        "source_run": str(run_dir),
        "top_n_no_oversampling_per_hospital_target": top_n,
        "best_oversampling_per_hospital_target": True,
        "selected_targets": targets,
        "selected_hospitals": hospitals,
        "cohort_hospitals": cohort_hospitals,
        "include_pooled_cohort": include_pooled_cohort,
        "rfecv_step_fraction": rfecv_step_fraction,
        "perform_rfecv": perform_rfecv,
        "selection_basis": "validation only; ties broken by global_index",
        "runs": runs,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    exported = []
    for row in selected.to_dict("records"):
        exported.append({
            "hospital": row["hospital"],
            "target": row["target"],
            "rank": int(row["export_rank"]),
            "selection_type": row["selection_type"],
            "oversampling": row["oversampling"],
            "combination_name": row["combination_name"],
            "validation_main_metric": float(row["validation_main_metric"]),
            "main_metric": row["main_metric"],
            "exported_artifacts": [],
            "serialized_fitted_model": False,
        })

    (export_dir / "README.txt").write_text(
        "Next stage: ANALYSIS/04-TRAINING. selected_runs.json contains the run settings.\n"
        "This is a benchmark handoff; the training workflow generates its config from these settings.\n"
        "Prepare training with ANALYSIS/04-TRAINING/lablog --benchmark-export THIS_FOLDER --group-columns PATIENT_ID_COLUMN.\n"
        "The modelling adapter preserves hospital filters, feature views and preprocessing.\n"
        "Fit preprocessing within training folds; do not reuse exported fitted feature lists.\n"
        "Model parameter overrides supplement the benchmark model factory defaults.\n"
        "No training or job submission is performed by export.\n"
        f"Top {top_n} no-oversampling jobs plus the best oversampling job selected by validation rank, grouped by hospital and target.\n"
        "Only completed jobs with preprocessing settings matched to the matrix are included.\n"
        "Hospital 'all' denotes the pooled cohort. Test metrics are included for description;\n"
        "they were not used to select jobs. The benchmark does not save fitted estimators,\n"
        "so this export contains job summaries and evaluation/feature artifacts, not deployable model files.\n",
        encoding="utf-8",
    )
    (export_dir / "export_manifest.json").write_text(
        json.dumps({
            "run_dir": str(run_dir),
            "top_n_no_oversampling_per_hospital_target": top_n,
            "best_oversampling_per_hospital_target": True,
            "selected_targets": targets,
            "selected_hospitals": hospitals,
            "cohort_hospitals": cohort_hospitals,
            "include_pooled_cohort": include_pooled_cohort,
            "rfecv_step_fraction": rfecv_step_fraction,
            "perform_rfecv": perform_rfecv,
            "selection_metric": "validation main metric",
            "ranking_source": str(rankings_path),
            "models": exported,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    return export_dir


def main() -> None:
    package = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", nargs="?", help="Prepared benchmark run folder.")
    parser.add_argument("--analysis-dir", type=Path, default=package.parents[3] / "ANALYSIS/03-ML_BENCHMARK")
    parser.add_argument("--master", type=Path, default=package / "config/bacthecom.yml")
    parser.add_argument("--config", type=Path, help="Export YAML (default: ANALYSIS/03-ML_BENCHMARK/export_config.yml).")
    parser.add_argument("--training-dir", type=Path, help="Destination root (default: sibling 04-TRAINING).")
    parser.add_argument("--top-n", type=int)
    parser.add_argument("--targets", nargs="+")
    parser.add_argument("--hospitals", nargs="+")
    parser.add_argument("--cohort-hospitals", nargs="+")
    parser.add_argument("--include-pooled-cohort", action="store_true", default=None)
    parser.add_argument("--rfecv-step-fraction", type=float, help="RFECV removal fraction for generated training config.")
    args = parser.parse_args()

    analysis_dir = args.analysis_dir.resolve()
    config_path = (args.config or analysis_dir / "export_config.yml").resolve()
    export_config = {}
    if config_path.is_file():
        export_config = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(export_config, dict):
            parser.error(f"Export config must contain a YAML mapping: {config_path}")

    def configured(name: str, cli_value, default=None):
        return cli_value if cli_value is not None else export_config.get(name, default)

    run_folder = configured("run_folder", args.run_dir)
    top_n = configured("top_n", args.top_n, 3)
    targets = configured("targets", args.targets)
    hospitals = configured("hospitals", args.hospitals)
    cohort_hospitals = configured("cohort_hospitals", args.cohort_hospitals)
    include_pooled = configured("include_pooled_cohort", args.include_pooled_cohort, False)
    training_dir = configured("training_dir", args.training_dir)
    rfecv_step_fraction = configured("rfecv_step_fraction", args.rfecv_step_fraction)
    perform_rfecv = configured("perform_rfecv", None, "nested")
    if perform_rfecv is True:
        perform_rfecv = "nested"
    if perform_rfecv not in (False, "grouped", "nested"):
        parser.error("perform_rfecv must be false, 'grouped', or 'nested'")

    if top_n is None or int(top_n) < 1:
        parser.error("--top-n must be at least 1")
    run_dir = resolve_run(run_folder, analysis_dir, args.master.resolve())
    output = export(
        run_dir,
        int(top_n),
        (Path(training_dir).expanduser() if training_dir else analysis_dir.parent / "04-TRAINING").resolve(),
        targets,
        hospitals,
        cohort_hospitals,
        bool(include_pooled),
        rfecv_step_fraction,
        perform_rfecv,
    )
    print(f"Export config: {config_path if config_path.is_file() else 'none (CLI/defaults)'}")
    print(f"Next stage: {output / 'selected_runs.json'}")
    print(f"Exported top {top_n} jobs per hospital/target to {output}")


if __name__ == "__main__":
    main()
