"""Train benchmark-selected full-data models with patient-grouped validation."""
from __future__ import annotations

import json
import re
import copy
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .data import filter_population, load_dataset
from .model_pipeline import build_pipeline, candidate_columns, positive_class_weight, validate_settings
from .optuna_search import optimize
from .preprocessing_audit import save_preprocessing_audit
from .reporting import log_progress, save_fold_balance, save_json, save_run_summary, save_training_predictions
from .shap_values import save_shap_values
from .rfecv import grouped_folds
from .thresholds import binary_metrics
from .thresholds import select_thresholds


def read_config(path):
    path = Path(path)
    cfg = json.loads(path.read_text())
    required = {
        "data", "output_dir", "training", "runs", "group_columns", "benchmark_handoff",
        "benchmark_pipeline", "rfecv",
    }
    optional = {"feature_exclusion_patterns", "calibration_variants"}
    optional.update({"threshold_selection", "evaluation"})
    if not required <= set(cfg) or set(cfg) - required - optional:
        raise ValueError(f"Config keys must be {sorted(required | optional)}")
    cfg["data"] = str((path.parent / cfg["data"]).resolve())
    cfg["output_dir"] = str((path.parent / cfg["output_dir"]).resolve())
    if not cfg["group_columns"]:
        raise ValueError("Configure group_columns with patient identifier columns")
    if not cfg["runs"]:
        raise ValueError("Configure at least one benchmark-selected run")

    threshold_selection = cfg.setdefault(
        "threshold_selection", {"optimal_metric": "f1", "target_recall": 0.80}
    )
    if set(threshold_selection) != {"optimal_metric", "target_recall"}:
        raise ValueError("threshold_selection must contain optimal_metric and target_recall")
    if threshold_selection["optimal_metric"] != "f1":
        raise ValueError("Only optimal_metric='f1' is currently supported")
    if not 0 < float(threshold_selection["target_recall"]) <= 1:
        raise ValueError("threshold_selection.target_recall must be in (0, 1]")
    evaluation = cfg.setdefault("evaluation", {"nested_cv": {"enabled": False}})
    if set(evaluation) != {"nested_cv"}:
        raise ValueError("evaluation must contain only nested_cv")
    nested_cv = evaluation["nested_cv"]
    nested_keys = {"enabled", "cv_splits", "inner_cv_splits", "n_trials", "timeout_seconds"}
    if set(nested_cv) != nested_keys:
        raise ValueError(f"evaluation.nested_cv must contain {sorted(nested_keys)}")
    if nested_cv["enabled"] and (
        nested_cv["cv_splits"] < 2 or nested_cv["inner_cv_splits"] < 2 or nested_cv["n_trials"] < 1
    ):
        raise ValueError("Invalid nested grouped-CV settings")
    if nested_cv["timeout_seconds"] is not None and nested_cv["timeout_seconds"] <= 0:
        raise ValueError("evaluation.nested_cv.timeout_seconds must be positive or null")

    training_cfg = cfg["training"]
    training_keys = {
        "n_trials", "cv_splits", "n_cpus", "threshold", "pruning",
        "pruning_startup_trials", "pruning_min_folds", "timeout_seconds",
    }
    if set(training_cfg) - training_keys:
        raise ValueError(f"Unsupported training settings: {sorted(set(training_cfg) - training_keys)}")
    if training_cfg["n_trials"] < 1 or training_cfg["cv_splits"] < 2 or training_cfg["n_cpus"] < 1:
        raise ValueError("Invalid training settings")
    if training_cfg["threshold"] is not None and not 0 < training_cfg["threshold"] < 1:
        raise ValueError("training.threshold must be between 0 and 1")
    timeout = training_cfg.get("timeout_seconds")
    if timeout is not None and timeout <= 0:
        raise ValueError("training.timeout_seconds must be positive or null")

    rfecv_cfg = cfg["rfecv"]
    if (rfecv_cfg["cv_splits"] < 2 or rfecv_cfg["min_features_to_select"] < 1
            or not 0 < rfecv_cfg["step_fraction"] < 1 or rfecv_cfg["permutation_repeats"] < 1):
        raise ValueError("Invalid RFECV settings")

    names = set()
    for run in cfg["runs"]:
        name = run.get("name", "")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name) or name in (".", ".."):
            raise ValueError("Run name must contain only letters, digits, '.', '_' or '-'")
        if name in names:
            raise ValueError(f"Duplicate run name: {name}")
        names.add(name)
        if run.get("mode") != "TARGET" or "benchmark" not in run:
            raise ValueError(f"Run {name}: only direct benchmark-selected targets are supported")
        validate_settings(run["benchmark"])
        if run["target"] != run["benchmark"]["target"]["name"]:
            raise ValueError(f"Run {name}: target does not match the benchmark handoff")
        if Path(run["benchmark"]["data"]["input_csv"]).resolve() != Path(cfg["data"]):
            raise ValueError("Training input must match the exported benchmark data")
    return cfg


def validate_run(data, X, groups, cfg, run):
    data, X, groups = filter_population(data, X, groups, run)
    target = run["target"]
    valid = data[target].notna()
    X, y, groups = X.loc[valid], data.loc[valid, target], groups.loc[valid]
    task_type = run["benchmark"]["target"]["task_type"]
    if task_type == "binary":
        y = y.astype(int)
    hospital_column = run["benchmark"]["data"].get("hospital_column", "hospital")
    cohorts = data[hospital_column] if hospital_column in data.columns else None
    folds = grouped_folds(
        X, y, groups, cfg["training"]["cv_splits"], run["seed"], cohorts, task_type
    )

    columns = candidate_columns(
        X, run["benchmark"], cfg["group_columns"], cfg.get("feature_exclusion_patterns", [])
    )
    for train, validation in folds:
        if task_type == "binary":
            grouped_folds(
                X.iloc[train], y.iloc[train], groups.iloc[train],
                cfg["rfecv"]["cv_splits"], run["seed"],
                None if cohorts is None else cohorts.iloc[train], task_type,
            )
        elif groups.iloc[train].nunique() < 2:
            raise ValueError("RFECV requires at least two patient groups in each training fold")
        pipeline = build_pipeline(
            X.iloc[train], run, cfg, columns,
            run["benchmark"].get("model_parameter_overrides", {}),
            y.iloc[train],
        )
        pipeline[:-1].fit(X.iloc[train], y.iloc[train])
        pipeline[:-1].transform(X.iloc[validation])
    print(
        f"Validated {run['name']}: {len(y)} target rows, {groups.nunique()} patient groups, "
        f"{len(columns)} candidate features, {len(folds)} grouped folds",
        flush=True,
    )


def prepare_output_for_retry(output_dir):
    """Skip completed runs, resume checkpointed attempts, archive other failures."""
    if not output_dir.exists():
        return "run"
    if (output_dir / "COMPLETE.json").is_file():
        return "complete"
    predictions = output_dir / "predictions"
    # Nested CV stores one independently resumable Optuna/RFECV checkpoint per
    # outer fold, rather than at predictions/ itself.
    checkpoint_names = ("rfecv_history.json", "optuna.db")
    recoverable = any((predictions / name).is_file() for name in checkpoint_names)
    if not recoverable and predictions.is_dir():
        recoverable = any(
            path.is_file()
            for name in checkpoint_names
            for path in predictions.rglob(name)
        )
    if not (output_dir / "FAILED.json").is_file():
        if recoverable:
            print(f"Resuming incomplete run: {output_dir.name}", flush=True)
            return "run"
        raise FileExistsError(
            f"Output directory exists without a completion marker or recoverable checkpoint: {output_dir}. "
            "Inspect it before retrying."
        )
    if recoverable:
        (output_dir / "FAILED.json").unlink()
        print(f"Resuming failed run from checkpoint: {output_dir.name}", flush=True)
        return "run"
    stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
    archive = output_dir.with_name(output_dir.name + f".failed_{stamp}")
    counter = 1
    while archive.exists():
        archive = output_dir.with_name(output_dir.name + f".failed_{stamp}_{counter}")
        counter += 1
    output_dir.rename(archive)
    print(f"Archived failed attempt: {archive}", flush=True)
    return "run"


def ensure_shap_artifacts(data, X, cfg, run, output_dir):
    """Create or retry SHAP outputs from an already completed model."""
    predictions_dir = Path(output_dir) / "predictions"
    metadata_path = predictions_dir / "shap_metadata.json"
    if metadata_path.is_file():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            required_files = {
                "shap_values.npz",
                "shap_features.csv",
                "shap_matrix.csv",
                "shap_importance.csv",
            }
            if metadata.get("status") == "complete" and all(
                (predictions_dir / name).is_file() for name in required_files
            ):
                return
        except (OSError, json.JSONDecodeError):
            pass

    data, X, _ = filter_population(data, X, pd.Series(data.index, index=data.index), run)
    target = run["target"]
    valid = data[target].notna()
    X, y = X.loc[valid], data.loc[valid, target].astype(float)
    if run["benchmark"]["target"]["task_type"] == "binary":
        y = y.astype(int)
    model = joblib.load(Path(output_dir) / "full_model.joblib")
    log_progress(f"Retrying SHAP artifacts for completed run {run['name']}")
    save_shap_values(model, X, y, predictions_dir, run["name"], run["seed"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("status") == "complete":
        summary_path = Path(output_dir) / "summary.json"
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            summary.setdefault("artifacts", {})["shap_matrix"] = "predictions/shap_matrix.csv"
            save_json(summary_path, summary)


def ensure_oof_artifacts(data, X, groups, cfg, run, output_dir):
    """Backfill grouped OOF predictions for completed runs created before export."""
    output_dir = Path(output_dir)
    predictions_dir = output_dir / "predictions"
    output_path = predictions_dir / "oof_predictions.csv"
    if output_path.is_file():
        return
    folds_path = predictions_dir / "cv_folds.csv"
    progress_path = predictions_dir / "rfecv_history.json"
    optimization_path = predictions_dir / "optimization_summary.json"
    missing = [path.name for path in (folds_path, progress_path, optimization_path) if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Cannot backfill OOF predictions for {run['name']}; missing artifacts: {missing}"
        )

    from bacthecom.episode_identity import EPISODE_KEYS, attach_episode_ids

    population, population_X, _ = filter_population(data, X, groups, run)
    target = run["target"]
    valid_target = population[target].notna()
    X_valid = population_X.loc[valid_target]
    y = population.loc[valid_target, target].astype(float)
    task_type = run["benchmark"]["target"]["task_type"]
    if task_type == "binary":
        y = y.astype(int)

    fold_by_row = pd.read_csv(folds_path).set_index("row_index")["fold"]
    fold_ids = fold_by_row.reindex(X_valid.index).to_numpy()
    if pd.isna(fold_ids).any():
        raise ValueError(f"Saved grouped folds do not cover every eligible row for {run['name']}")
    progress = json.loads(progress_path.read_text(encoding="utf-8"))
    params = json.loads(optimization_path.read_text(encoding="utf-8"))["best_params"]
    prediction = pd.Series(index=X_valid.index, dtype=float)
    for fold in sorted(pd.unique(fold_ids)):
        fold_number = int(fold)
        valid_index = X_valid.index[fold_ids == fold]
        train_index = X_valid.index[fold_ids != fold]
        columns = progress["outer_folds"][f"fold_{fold_number}"]["selected_features"]
        pipeline = build_pipeline(X_valid.loc[train_index], run, cfg, columns, params, y.loc[train_index])
        pipeline.fit(X_valid.loc[train_index], y.loc[train_index])
        prediction.loc[valid_index] = (
            pipeline.predict_proba(X_valid.loc[valid_index])[:, 1]
            if task_type == "binary" else pipeline.predict(X_valid.loc[valid_index])
        )
    if prediction.isna().any():
        raise RuntimeError(f"Grouped CV did not predict every eligible row for {run['name']}")

    frame = pd.DataFrame({
        "row_index": X_valid.index,
        "target": y.to_numpy(),
        "prediction": prediction.to_numpy(),
        "fold": fold_ids.astype(int),
    })
    if task_type == "binary":
        frame["prediction_label"] = (
            prediction.to_numpy() >= cfg["training"]["threshold"]
        ).astype(int)
    for column in dict.fromkeys([*EPISODE_KEYS, "episode_id"]):
        if column in X_valid:
            frame[column] = X_valid[column].to_numpy()
    attach_episode_ids(frame, X_valid).to_csv(output_path, index=False)

    summary_path = output_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    summary.setdefault("artifacts", {})["oof_predictions"] = "predictions/oof_predictions.csv"
    save_json(summary_path, summary)


def evaluate_nested_cv(X, y, groups, cfg, run, output_dir):
    """Evaluate tuning and threshold selection on patient-held-out outer folds."""
    settings = cfg["evaluation"]["nested_cv"]
    if not settings["enabled"]:
        return None
    task_type = run["benchmark"]["target"]["task_type"]
    hospital_column = run["benchmark"]["data"].get("hospital_column", "hospital")
    cohorts = X[hospital_column] if hospital_column in X.columns else None
    folds = grouped_folds(
        X, y, groups, settings["cv_splits"], run["seed"], cohorts, task_type
    )
    output_dir = Path(output_dir)
    nested_dir = output_dir / "nested_cv"
    nested_dir.mkdir(parents=True, exist_ok=True)
    save_fold_balance(
        nested_dir / "outer_fold_balance.csv", folds, X, y, groups, cohorts
    )
    prediction = pd.Series(index=X.index, dtype=float)
    fold_ids = pd.Series(index=X.index, dtype="Int64")
    threshold_f1 = pd.Series(index=X.index, dtype=float)
    threshold_recall = pd.Series(index=X.index, dtype=float)
    threshold_youden = pd.Series(index=X.index, dtype=float)

    for fold_index, (train_idx, valid_idx) in enumerate(folds):
        fold_dir = nested_dir / f"outer_fold_{fold_index}"
        inner_cfg = copy.deepcopy(cfg)
        inner_cfg["training"]["cv_splits"] = settings["inner_cv_splits"]
        inner_cfg["training"]["n_trials"] = settings["n_trials"]
        inner_cfg["training"]["timeout_seconds"] = settings["timeout_seconds"]
        log_progress(
            f"Nested evaluation {run['name']}: outer fold {fold_index + 1}/{len(folds)} "
            f"(inner trials <= {settings['n_trials']}, timeout={settings['timeout_seconds']}s)"
        )
        fold_model, _ = optimize(
            X.iloc[train_idx], y.iloc[train_idx], groups.iloc[train_idx],
            inner_cfg, run, fold_dir,
        )
        save_preprocessing_audit(
            fold_model, X.iloc[train_idx],
            fold_dir / "preprocessing_audit" / "outer_validation",
            groups=groups.iloc[train_idx],
            transform_frames={"outer_validation": X.iloc[valid_idx]},
        )
        if task_type == "binary":
            fold_score = fold_model.predict_proba(X.iloc[valid_idx])[:, 1]
            threshold_doc = json.loads((fold_dir / "thresholds.json").read_text())
            f1_cut = float(threshold_doc["optimal_f1"]["threshold"])
            recall_cut = float(threshold_doc["target_recall"]["threshold"])
            youden_cut = float(threshold_doc["youden"]["threshold"])
            threshold_f1.iloc[valid_idx] = f1_cut
            threshold_recall.iloc[valid_idx] = recall_cut
            threshold_youden.iloc[valid_idx] = youden_cut
        else:
            fold_score = fold_model.predict(X.iloc[valid_idx])
        prediction.iloc[valid_idx] = np.asarray(fold_score, dtype=float)
        fold_ids.iloc[valid_idx] = fold_index

    if prediction.isna().any() or fold_ids.isna().any():
        raise RuntimeError("Nested grouped CV did not predict every eligible row")
    frame = pd.DataFrame({
        "row_index": X.index,
        "target": y.to_numpy(),
        "prediction": prediction.to_numpy(),
        "fold": fold_ids.astype(int).to_numpy(),
    })
    if task_type == "binary":
        fixed_threshold = cfg["training"].get("threshold")
        frame["threshold_0_5"] = 0.5
        frame["prediction_label_0_5"] = (prediction.to_numpy() >= 0.5).astype(int)
        if fixed_threshold is not None:
            frame["threshold_fixed"] = float(fixed_threshold)
            frame["prediction_label"] = (prediction.to_numpy() >= fixed_threshold).astype(int)
        frame["threshold_optimal_f1"] = threshold_f1.to_numpy()
        frame["prediction_label_optimal_f1"] = (
            prediction.to_numpy() >= threshold_f1.to_numpy()
        ).astype(int)
        frame["threshold_target_recall"] = threshold_recall.to_numpy()
        frame["prediction_label_target_recall"] = (
            prediction.to_numpy() >= threshold_recall.to_numpy()
        ).astype(int)
        frame["threshold_youden"] = threshold_youden.to_numpy()
        frame["prediction_label_youden"] = (
            prediction.to_numpy() >= threshold_youden.to_numpy()
        ).astype(int)
    from bacthecom.episode_identity import EPISODE_KEYS, attach_episode_ids
    for column in dict.fromkeys([*EPISODE_KEYS, "episode_id"]):
        if column in X:
            frame[column] = X[column].to_numpy()
    attach_episode_ids(frame, X).to_csv(output_dir / "nested_oof_predictions.csv", index=False)

    report = {
        "schema_version": 1,
        "evaluation_scope": "nested_grouped_oof; each outer fold excludes its patients from tuning and threshold selection",
        "outer_folds": len(folds),
        "inner_cv_splits": settings["inner_cv_splits"],
        "inner_n_trials": settings["n_trials"],
        "inner_timeout_seconds": settings["timeout_seconds"],
        "group_columns": cfg["group_columns"],
        "n_rows": len(X), "n_patient_groups": int(groups.nunique()),
        "folds": {},
    }
    pooled_frame = frame
    if task_type == "binary":
        report["pooled_outer_oof"] = {
            "threshold_0_5": binary_metrics(
                pooled_frame["target"], pooled_frame["prediction"], 0.5,
            ),
            "youden_threshold": binary_metrics(
                pooled_frame["target"], pooled_frame["prediction"],
                pooled_frame["threshold_youden"],
            ),
            "optimal_f1_threshold": binary_metrics(
                pooled_frame["target"], pooled_frame["prediction"],
                pooled_frame["threshold_optimal_f1"],
            ),
            "target_recall_threshold": binary_metrics(
                pooled_frame["target"], pooled_frame["prediction"],
                pooled_frame["threshold_target_recall"],
            ),
        }
        if cfg["training"].get("threshold") is not None:
            report["pooled_outer_oof"]["fixed_threshold"] = binary_metrics(
                pooled_frame["target"], pooled_frame["prediction"], cfg["training"]["threshold"]
            )
        if hospital_column in X:
            report["by_hospital_outer_oof"] = {}
            hospital_values = X[hospital_column].astype("string").fillna("<missing>")
            for hospital in sorted(hospital_values.unique().tolist(), key=str):
                mask = hospital_values.eq(hospital).to_numpy()
                hospital_frame = frame.loc[mask]
                if hospital_frame.empty:
                    continue
                report["by_hospital_outer_oof"][str(hospital)] = {
                    "n": int(len(hospital_frame)),
                    "positive_count": int(hospital_frame["target"].sum()),
                    "threshold_0_5": binary_metrics(
                        hospital_frame["target"], hospital_frame["prediction"], 0.5,
                    ),
                    "youden_threshold": binary_metrics(
                        hospital_frame["target"], hospital_frame["prediction"],
                        hospital_frame["threshold_youden"],
                    ),
                    "optimal_f1_threshold": binary_metrics(
                        hospital_frame["target"], hospital_frame["prediction"],
                        hospital_frame["threshold_optimal_f1"],
                    ),
                    "target_recall_threshold": binary_metrics(
                        hospital_frame["target"], hospital_frame["prediction"],
                        hospital_frame["threshold_target_recall"],
                    ),
                }
                if cfg["training"].get("threshold") is not None:
                    report["by_hospital_outer_oof"][str(hospital)]["fixed_threshold"] = binary_metrics(
                        hospital_frame["target"], hospital_frame["prediction"], cfg["training"]["threshold"]
                    )
    for index, (train_idx, valid_idx) in enumerate(folds):
        item = {
            "train_rows": len(train_idx), "validation_rows": len(valid_idx),
            "train_patient_groups": int(groups.iloc[train_idx].nunique()),
            "validation_patient_groups": int(groups.iloc[valid_idx].nunique()),
        }
        if task_type == "binary":
            fold_frame = frame.loc[frame["fold"].eq(index)]
            item["threshold_0_5"] = binary_metrics(
                fold_frame["target"], fold_frame["prediction"], 0.5,
            )
            if cfg["training"].get("threshold") is not None:
                item["fixed_threshold"] = binary_metrics(
                    fold_frame["target"], fold_frame["prediction"], cfg["training"]["threshold"]
                )
            item["optimal_f1_threshold"] = binary_metrics(
                fold_frame["target"], fold_frame["prediction"],
                fold_frame["threshold_optimal_f1"].iloc[0],
            )
            item["target_recall_threshold"] = binary_metrics(
                fold_frame["target"], fold_frame["prediction"],
                fold_frame["threshold_target_recall"].iloc[0],
            )
            item["youden_threshold"] = binary_metrics(
                fold_frame["target"], fold_frame["prediction"],
                fold_frame["threshold_youden"].iloc[0],
            )
            item["thresholds_selected_on_inner_oof"] = {
                "youden": float(fold_frame["threshold_youden"].iloc[0]),
                "optimal_f1": float(fold_frame["threshold_optimal_f1"].iloc[0]),
                "target_recall": float(fold_frame["threshold_target_recall"].iloc[0]),
                "requested_recall": cfg["threshold_selection"]["target_recall"],
            }
        report["folds"][f"outer_fold_{index}"] = item
    save_json(output_dir / "nested_evaluation.json", report)
    return report


def train_run(data, X, groups, cfg, run, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    data, X, groups = filter_population(data, X, groups, run)
    target = run["target"]
    valid = data[target].notna()
    X, y, groups = X.loc[valid], data.loc[valid, target].astype(float), groups.loc[valid]
    if run["benchmark"]["target"]["task_type"] == "binary":
        y = y.astype(int)
        class_counts = y.value_counts().reindex([0, 1], fill_value=0)
        save_json(output_dir / "class_balance.json", {
            "target": target,
            "negative_count": int(class_counts.loc[0]),
            "positive_count": int(class_counts.loc[1]),
            "negative_to_positive_weight": positive_class_weight(y),
            "weighting": "computed from each model fit's training partition; balanced class weights for sklearn, LightGBM and CatBoost classifiers; scale_pos_weight for XGBoost",
        })
    if groups.nunique() < 2:
        raise ValueError("Full-data Optuna requires at least two independent patient groups")

    predictions_dir = output_dir / "predictions"
    evaluate_nested_cv(X, y, groups, cfg, run, predictions_dir)
    model, params = optimize(X, y, groups, cfg, run, predictions_dir)
    joblib.dump(model, output_dir / "full_model.joblib")
    binary = run["benchmark"]["target"]["task_type"] == "binary"
    prediction = model.predict_proba(X)[:, 1] if binary else model.predict(X)
    save_training_predictions(
        predictions_dir / "training_predictions.csv", X, y, prediction,
        binary, cfg["training"]["threshold"],
        json.loads((predictions_dir / "thresholds.json").read_text()) if binary else None,
    )
    save_shap_values(model, X, y, predictions_dir, run["name"], run["seed"])
    save_run_summary(
        output_dir, cfg, run, len(X), groups.nunique(), params,
        dropped_missing_target_rows=int((~valid).sum()),
    )
    save_json(output_dir / "COMPLETE.json", {"status": "complete", "mode": "full_data_grouped_cv"})


def run(config_path, run_name=None, validate_only=False):
    """Execute configured training runs; argument parsing belongs to cli.py."""
    cfg = read_config(Path(config_path).resolve())
    data, X, groups = load_dataset(cfg)
    runs = [run for run in cfg["runs"] if run_name is None or run["name"] == run_name]
    if not runs:
        raise ValueError(f"No configured run matches --run {run_name!r}")
    log_progress(f"Loaded {len(data)} rows, {X.shape[1]} predictors, {groups.nunique()} patient groups")
    for run in runs:
        output_dir = Path(cfg["output_dir"]) / run["name"]
        if validate_only:
            validate_run(data, X, groups, cfg, run)
            continue
        try:
            if prepare_output_for_retry(output_dir) == "complete":
                ensure_oof_artifacts(data, X, groups, cfg, run, output_dir)
                ensure_shap_artifacts(data, X, cfg, run, output_dir)
                log_progress(f"Skipping completed run: {run['name']}")
                continue
            train_run(data, X, groups, cfg, run, output_dir)
        except Exception as error:
            if output_dir.exists() and not (output_dir / "COMPLETE.json").exists():
                save_json(output_dir / "FAILED.json", {"error": repr(error)})
            raise
