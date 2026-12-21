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
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss

from .data import filter_population, hospital_column, load_dataset
from .model_pipeline import build_pipeline, candidate_columns, positive_class_weight, validate_settings
from .metrics import save_run_metrics
from .optuna_search import optimize
from .preprocessing_audit import save_preprocessing_audit
from .reporting import log_pipeline_trace, log_progress, save_fold_balance, save_json, save_run_summary, save_train_test_assignments, save_training_predictions
from .shap_values import save_shap_values
from .rfecv import grouped_folds, grouped_train_test_split
from .thresholds import binary_metrics
from .thresholds import select_thresholds
from bacthecom.tracking import TrackingSession

TRAINING_MODE = "development_grouped_cv_test_holdout"


def read_config(path):
    path = Path(path)
    cfg = json.loads(path.read_text())
    required = {
        "data", "output_dir", "training", "runs", "group_columns", "benchmark_handoff",
        "benchmark_pipeline", "rfecv",
    }
    optional = {"feature_exclusion_patterns", "calibration_variants", "perform_rfecv", "holdout", "tracking", "optuna"}
    optional.update({"threshold_selection", "evaluation"})
    if not required <= set(cfg) or set(cfg) - required - optional:
        raise ValueError(f"Config keys must be {sorted(required | optional)}")
    cfg["data"] = str((path.parent / cfg["data"]).resolve())
    cfg["output_dir"] = str((path.parent / cfg["output_dir"]).resolve())
    # Centralize tracking and Optuna state at the analysis level. Each job is
    # still an independent MLflow run and Optuna study.
    analysis_dir = path.parent
    analysis_name = re.sub(r"^\d{8}_", "", analysis_dir.name)
    training_root = analysis_dir.parent
    tracking = cfg.setdefault("tracking", {})
    tracking["enabled"] = bool(tracking.get("enabled", True))
    tracking.setdefault("strict", False)
    tracking["experiment"] = analysis_name or "bacthecom_training"
    tracking["tracking_uri"] = "sqlite:///" + str(
        training_root / "bacthecom_training_mlflow" / "bacthecom_training_mlflow.db"
    )
    tracking["artifact_location"] = str(
        training_root / "bacthecom_training_mlflow" / "artifacts"
    )
    tracking["log_artifacts"] = True
    optuna = cfg.setdefault("optuna", {})
    optuna["storage_path"] = str(
        Path(cfg["output_dir"]) / str(optuna.get("database", "optuna.db"))
    )
    optuna.setdefault("study_name", "run_name")
    optuna.setdefault("cv_splits", 3)
    if not cfg["group_columns"]:
        raise ValueError("Configure group_columns with patient identifier columns")
    if not cfg["runs"]:
        raise ValueError("Configure at least one benchmark-selected run")

    holdout = cfg.setdefault("holdout", {
        "test_size": 0.35, "seed": 42, "stratify_by_hospital_and_target": True,
    })
    if set(holdout) != {"test_size", "seed", "stratify_by_hospital_and_target"}:
        raise ValueError("holdout must contain test_size, seed and stratify_by_hospital_and_target")
    if not 0 < float(holdout["test_size"]) < 1:
        raise ValueError("holdout.test_size must be between 0 and 1")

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
    nested_cv.setdefault("calibration_comparison", {
        "enabled": True,
        "methods": ["sigmoid", "isotonic"],
    })
    nested_keys = {
        "enabled", "cv_splits", "inner_cv_splits", "n_trials", "timeout_seconds",
        "calibration_comparison",
    }
    if set(nested_cv) != nested_keys:
        raise ValueError(f"evaluation.nested_cv must contain {sorted(nested_keys)}")
    if nested_cv["enabled"] and (
        nested_cv["cv_splits"] < 2 or nested_cv["inner_cv_splits"] < 2 or nested_cv["n_trials"] < 1
    ):
        raise ValueError("Invalid nested grouped-CV settings")
    if nested_cv["enabled"]:
        raise ValueError(
            "Nested CV is no longer part of the classical training workflow; "
            "use holdout.test_size with development CV instead"
        )
    if nested_cv["timeout_seconds"] is not None and nested_cv["timeout_seconds"] <= 0:
        raise ValueError("evaluation.nested_cv.timeout_seconds must be positive or null")
    comparison = nested_cv["calibration_comparison"]
    if set(comparison) != {"enabled", "methods"}:
        raise ValueError("calibration_comparison must contain enabled and methods")
    if comparison["enabled"] and set(comparison["methods"]) != {"sigmoid", "isotonic"}:
        raise ValueError("calibration_comparison.methods must contain sigmoid and isotonic")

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
    optuna_cfg = cfg["optuna"]
    if optuna_cfg["cv_splits"] < 2:
        raise ValueError("optuna.cv_splits must be at least 2")
    timeout = training_cfg.get("timeout_seconds")
    if timeout is not None and timeout <= 0:
        raise ValueError("training.timeout_seconds must be positive or null")

    rfecv_cfg = cfg["rfecv"]
    if (rfecv_cfg["cv_splits"] < 2 or rfecv_cfg["min_features_to_select"] < 1
            or not 0 < rfecv_cfg["step_fraction"] < 1 or rfecv_cfg["permutation_repeats"] < 1):
        raise ValueError("Invalid RFECV settings")
    mode = cfg.get("perform_rfecv", "nested")
    if mode is True:
        mode = "nested"
        cfg["perform_rfecv"] = mode
    if mode not in (False, "grouped", "nested"):
        raise ValueError("perform_rfecv must be false, 'grouped', or 'nested'")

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
    hospital_col = hospital_column(run["benchmark"])
    cohorts = data.loc[valid, hospital_col] if hospital_col in data.columns else None
    development_idx, test_idx = grouped_train_test_split(
        X, y, groups, cfg["holdout"]["test_size"], cfg["holdout"]["seed"], cohorts, task_type
    )
    X_development, y_development, groups_development = X.iloc[development_idx], y.iloc[development_idx], groups.iloc[development_idx]
    development_cohorts = None if cohorts is None else cohorts.iloc[development_idx]
    folds = grouped_folds(
        X_development, y_development, groups_development,
        cfg["training"]["cv_splits"], run["seed"], development_cohorts, task_type
    )

    columns = candidate_columns(
        X, run["benchmark"], cfg["group_columns"], cfg.get("feature_exclusion_patterns", [])
    )
    for train, validation in folds:
        if cfg.get("perform_rfecv", "nested") and task_type == "binary":
            grouped_folds(
                X_development.iloc[train], y_development.iloc[train], groups_development.iloc[train],
                cfg["rfecv"]["cv_splits"], run["seed"],
                None if development_cohorts is None else development_cohorts.iloc[train], task_type,
            )
        elif cfg.get("perform_rfecv", "nested") and groups_development.iloc[train].nunique() < 2:
            raise ValueError("RFECV requires at least two patient groups in each training fold")
    log_progress(
        f"Validated {run['name']}: development_rows={len(y_development)}, test_rows={len(test_idx)}, "
        f"development_patient_groups={groups_development.nunique()}, test_patient_groups={groups.iloc[test_idx].nunique()}, "
        f"candidate_features={len(columns)}, development_folds={len(folds)}"
    )


def prepare_output_for_retry(output_dir, shared_optuna_db=None):
    """Skip completed runs, resume checkpoints, archive unrecoverable attempts."""
    if not output_dir.exists():
        return "run"
    # A run produced by the previous full-cohort/nested-CV design must not be
    # silently treated as complete under the classical holdout design. Its
    # Optuna/RFECV checkpoints also have incompatible fold semantics.
    for metadata_path in (output_dir / "run_config.json", output_dir / "summary.json"):
        if not metadata_path.is_file():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        training_mode = metadata.get("training_mode")
        if training_mode is None and metadata_path.name == "summary.json":
            training_mode = metadata.get("evaluation_scope")
        if training_mode and training_mode not in {
            TRAINING_MODE,
            "grouped_cv_for_model_selection_plus_one_untouched_test_holdout",
        }:
            stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
            archive = output_dir.with_name(output_dir.name + f".pre_classical_{stamp}")
            counter = 1
            while archive.exists():
                archive = output_dir.with_name(output_dir.name + f".pre_classical_{stamp}_{counter}")
                counter += 1
            output_dir.rename(archive)
            print(f"Archived run from previous training design: {archive}", flush=True)
            return "run"
    if (output_dir / "COMPLETE.json").is_file():
        predictions = output_dir / "predictions"
        shap_files = (
            "shap_values.npz", "shap_features.csv",
            "shap_matrix.csv", "shap_importance.csv", "feature_expression.csv",
        )
        shap_complete = True
        for split in ("shap_development", "shap_validation", "shap_test"):
            split_dir = predictions / "shap" / split
            metadata_path = split_dir / "shap_metadata.json"
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                shap_complete &= (
                    metadata.get("status") == "complete"
                    and all((split_dir / name).is_file() for name in shap_files)
                )
            except (OSError, json.JSONDecodeError):
                shap_complete = False
        if shap_complete:
            return "complete"
        # Older runs could write COMPLETE.json even when SHAP generation
        # failed because save_shap_values records the exception instead of
        # raising it.  Make those runs resumable rather than silently skipping
        # them on the next Slurm submission.
        (output_dir / "COMPLETE.json").unlink()
        print(
            f"Completion marker missing valid SHAP artifacts; rerunning: {output_dir.name}",
            flush=True,
        )
    predictions = output_dir / "predictions"
    # Nested CV stores one independently resumable Optuna/RFECV checkpoint per
    # outer fold, rather than at predictions/ itself.
    checkpoint_names = ("rfecv_history.json", "optuna.db")
    recoverable = any((predictions / name).is_file() for name in checkpoint_names)
    if shared_optuna_db is not None and Path(shared_optuna_db).is_file():
        recoverable = True
    if not recoverable and predictions.is_dir():
        recoverable = any(
            path.is_file()
            for name in checkpoint_names
            for path in predictions.rglob(name)
        )
    if not recoverable:
        # Slurm can terminate a worker before the exception handler writes
        # FAILED.json (for example on a wall-time limit). Preserve the partial
        # directory, then allow the retry to start cleanly.
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        archive = output_dir.with_name(output_dir.name + f".interrupted_{stamp}")
        counter = 1
        while archive.exists():
            archive = output_dir.with_name(output_dir.name + f".interrupted_{stamp}_{counter}")
            counter += 1
        output_dir.rename(archive)
        print(f"Archived incomplete run without checkpoint: {archive}", flush=True)
        return "run"
    if not (output_dir / "FAILED.json").is_file():
        print(f"Resuming incomplete run: {output_dir.name}", flush=True)
        return "run"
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

    data, X, _ = filter_population(data, X, pd.Series(data.index, index=data.index), run)
    target = run["target"]
    valid = data[target].notna()
    X, y = X.loc[valid], data.loc[valid, target].astype(float)
    if run["benchmark"]["target"]["task_type"] == "binary":
        y = y.astype(int)
    model = joblib.load(Path(output_dir) / "full_model.joblib")
    log_progress(f"Retrying SHAP artifacts for completed run {run['name']}")
    shap_root = predictions_dir / "shap"
    save_shap_values(model, X, y, shap_root / "shap_development", run["name"], run["seed"], "development")
    oof = pd.read_csv(predictions_dir / "oof_predictions.csv")
    validation_index = pd.Index(oof["row_index"])
    save_shap_values(
        model, X.loc[validation_index], y.loc[validation_index],
        shap_root / "shap_validation", run["name"], run["seed"], "validation",
    )
    split = pd.read_csv(predictions_dir / "development_test_split.csv")
    test_index = pd.Index(split.loc[split["partition"].eq("test"), "row_index"])
    save_shap_values(
        model, X.loc[test_index], y.loc[test_index],
        shap_root / "shap_test", run["name"], run["seed"], "test",
    )
    summary_path = Path(output_dir) / "summary.json"
    if summary_path.is_file():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        summary.setdefault("artifacts", {})["shap"] = "predictions/shap/"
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
    hospital_col = hospital_column(run["benchmark"])
    cohorts = X[hospital_col] if hospital_col in X.columns else None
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
    calibration_settings = settings["calibration_comparison"]
    run_calibration = run["benchmark"].get("feature_policy", {}).get("calibration", {})
    compare_calibration = (
        task_type in {"binary", "conditional_binary"}
        and calibration_settings["enabled"]
        and run_calibration.get("enabled", False)
    )
    calibration_predictions = {
        method: pd.Series(index=X.index, dtype=float)
        for method in calibration_settings["methods"]
    } if compare_calibration else {}

    for fold_index, (train_idx, valid_idx) in enumerate(folds):
        fold_dir = nested_dir / f"outer_fold_{fold_index}"
        inner_cfg = copy.deepcopy(cfg)
        inner_cfg["optuna"]["cv_splits"] = settings["inner_cv_splits"]
        inner_cfg["training"]["n_trials"] = settings["n_trials"]
        inner_cfg["training"]["timeout_seconds"] = settings["timeout_seconds"]
        if inner_cfg.get("perform_rfecv", "nested") == "grouped":
            inner_cfg["perform_rfecv"] = False
        log_progress(
            f"Nested evaluation {run['name']}: outer fold {fold_index + 1}/{len(folds)} "
            f"(inner trials <= {settings['n_trials']}, timeout={settings['timeout_seconds']}s)"
        )
        fold_model, params = optimize(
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

        if compare_calibration:
            selected_columns = list(fold_model.named_steps["columns"].columns)
            current_method = run_calibration.get("method", "sigmoid")
            for method in calibration_settings["methods"]:
                if method == current_method:
                    calibrated_model = fold_model
                else:
                    comparison_run = copy.deepcopy(run)
                    comparison_policy = comparison_run["benchmark"]["feature_policy"]
                    comparison_policy["calibration"] = {
                        **run_calibration,
                        "enabled": True,
                        "method": method,
                    }
                    calibrated_model = build_pipeline(
                        X.iloc[train_idx], comparison_run, inner_cfg,
                        selected_columns, params, y.iloc[train_idx],
                    ).fit(X.iloc[train_idx], y.iloc[train_idx])
                calibration_predictions[method].iloc[valid_idx] = (
                    calibrated_model.predict_proba(X.iloc[valid_idx])[:, 1]
                )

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
    frame = attach_episode_ids(frame, X)

    calibration_report = None
    if compare_calibration:
        for method, values in calibration_predictions.items():
            frame[f"prediction_{method}"] = values.to_numpy()
        calibration_frame = frame[
            ["row_index", "target", "fold", *[f"prediction_{m}" for m in calibration_predictions]]
        ].copy()
        for column in frame.columns:
            if column not in calibration_frame.columns and column in X.columns:
                calibration_frame[column] = frame[column]
        calibration_path = output_dir / "nested_calibration_predictions.csv"
        calibration_frame.to_csv(calibration_path, index=False)
        calibration_report = {
            method: {
                "brier_score": float(brier_score_loss(y, values)),
                "log_loss": float(log_loss(y, np.clip(values, 1e-7, 1 - 1e-7))),
                "average_precision": float(average_precision_score(y, values)),
            }
            for method, values in calibration_predictions.items()
        }
    frame.to_csv(output_dir / "nested_oof_predictions.csv", index=False)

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
    if calibration_report is not None:
        report["calibration_comparison"] = {
            "methods": list(calibration_predictions),
            "predictions": "nested_calibration_predictions.csv",
            "metrics": calibration_report,
            "note": (
                "Both methods use the same outer-fold tuned features and model parameters; "
                "only the calibration method differs."
            ),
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
        if hospital_col in X:
            report["by_hospital_outer_oof"] = {}
            hospital_values = X[hospital_col].astype("string").fillna("<missing>")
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
    predictions_dir.mkdir(parents=True, exist_ok=True)
    hospital_col = hospital_column(run["benchmark"])
    cohorts = data.loc[valid, hospital_col] if hospital_col in data.columns else None
    development_idx, test_idx = grouped_train_test_split(
        X, y, groups, cfg["holdout"]["test_size"], cfg["holdout"]["seed"], cohorts,
        run["benchmark"]["target"]["task_type"],
    )
    development_X, development_y, development_groups = (
        X.iloc[development_idx], y.iloc[development_idx], groups.iloc[development_idx]
    )
    test_X, test_y, test_groups = X.iloc[test_idx], y.iloc[test_idx], groups.iloc[test_idx]
    development_cohorts = None if cohorts is None else cohorts.iloc[development_idx]
    test_cohorts = None if cohorts is None else cohorts.iloc[test_idx]
    binary = run["benchmark"]["target"]["task_type"] == "binary"
    save_train_test_assignments(
        predictions_dir / "development_test_split.csv", X, y, groups,
        development_idx, test_idx, cohorts,
    )
    save_json(predictions_dir / "holdout_balance.json", {
        "test_size_requested": float(cfg["holdout"]["test_size"]),
        "development_rows": int(len(development_idx)),
        "test_rows": int(len(test_idx)),
        "development_patient_groups": int(development_groups.nunique()),
        "test_patient_groups": int(test_groups.nunique()),
        "development_positive_cases": int(development_y.sum()) if run["benchmark"]["target"]["task_type"] == "binary" else None,
        "test_positive_cases": int(test_y.sum()) if run["benchmark"]["target"]["task_type"] == "binary" else None,
        "development_prevalence": float(development_y.mean()) if run["benchmark"]["target"]["task_type"] == "binary" else None,
        "test_prevalence": float(test_y.mean()) if run["benchmark"]["target"]["task_type"] == "binary" else None,
        "test_hospitals": sorted(test_cohorts.astype("string").fillna("<missing>").unique().tolist()) if test_cohorts is not None else ["all"],
        "note": "The test partition was selected before RFECV, Optuna, threshold selection and calibration and is not used for fitting.",
    })
    if binary:
        save_json(output_dir / "class_balance.json", {
            "target": target,
            "overall": {"negative_count": int((y == 0).sum()), "positive_count": int((y == 1).sum())},
            "development": {"negative_count": int((development_y == 0).sum()), "positive_count": int((development_y == 1).sum())},
            "test": {"negative_count": int((test_y == 0).sum()), "positive_count": int((test_y == 1).sum())},
            "negative_to_positive_weight": positive_class_weight(development_y),
            "weighting": "computed from each model fit's training partition; the test partition is never used for fitting",
        })
    log_progress(
        f"Holdout split {run['name']}: development={len(development_idx)} rows/{development_groups.nunique()} groups, "
        f"test={len(test_idx)} rows/{test_groups.nunique()} groups"
    )
    model, params = optimize(development_X, development_y, development_groups, cfg, run, predictions_dir)
    joblib.dump(model, output_dir / "full_model.joblib")
    development_prediction = model.predict_proba(development_X)[:, 1] if binary else model.predict(development_X)
    test_prediction = model.predict_proba(test_X)[:, 1] if binary else model.predict(test_X)
    threshold_doc = json.loads((predictions_dir / "thresholds.json").read_text()) if binary else None
    save_training_predictions(
        predictions_dir / "insample_predictions.csv", development_X, development_y, development_prediction,
        binary, cfg["training"]["threshold"],
        threshold_doc,
    )
    save_training_predictions(
        predictions_dir / "test_predictions.csv", test_X, test_y, test_prediction,
        binary, cfg["training"]["threshold"], threshold_doc,
    )
    # Keep all split-specific SHAP artifacts together. Validation uses the
    # development OOF row set produced by optimize(); the final development
    # model is used for the explanations, so the metadata records the split
    # explicitly and row_index keeps the values joinable to predictions.
    shap_root = predictions_dir / "shap"
    save_shap_values(
        model, development_X, development_y,
        shap_root / "shap_development", run["name"], run["seed"], "development",
    )
    oof_predictions = pd.read_csv(predictions_dir / "oof_predictions.csv")
    validation_index = pd.Index(oof_predictions["row_index"])
    validation_X = development_X.loc[validation_index]
    validation_y = development_y.loc[validation_index]
    save_shap_values(
        model, validation_X, validation_y,
        shap_root / "shap_validation", run["name"], run["seed"], "validation",
    )
    save_shap_values(
        model, test_X, test_y,
        shap_root / "shap_test", run["name"], run["seed"], "test",
    )
    required_shap_files = (
        "shap_values.npz", "shap_features.csv",
        "shap_matrix.csv", "shap_importance.csv", "feature_expression.csv",
    )
    for split in ("shap_development", "shap_validation", "shap_test"):
        split_dir = shap_root / split
        metadata_path = split_dir / "shap_metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            raise RuntimeError(
                f"{split} SHAP artifacts were not generated for {run['name']}"
            ) from error
        if (
            metadata.get("status") != "complete"
            or not all((split_dir / name).is_file() for name in required_shap_files)
        ):
            raise RuntimeError(
                f"{split} SHAP artifacts were not generated for {run['name']}; "
                f"see {metadata_path}"
            )
    save_run_metrics(output_dir, run, cfg)
    save_run_summary(
        output_dir, cfg, run, len(development_X), development_groups.nunique(), params,
        dropped_missing_target_rows=int((~valid).sum()),
        holdout={
            "test_rows": len(test_X), "test_groups": test_groups.nunique(),
            "test_size": cfg["holdout"]["test_size"],
        },
    )
    save_json(output_dir / "COMPLETE.json", {"status": "complete", "mode": TRAINING_MODE})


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
        tags = {
            "workflow": "modelling",
            "run": run["name"],
            "target": run["target"],
            "algorithm": run["algorithm"],
            "hospital": str(run.get("benchmark", {}).get("hospital", "all")),
        }
        with TrackingSession(cfg, run["name"], params=run, tags=tags) as tracking:
            try:
                if prepare_output_for_retry(
                    output_dir, shared_optuna_db=cfg["optuna"]["storage_path"]
                ) == "complete":
                    ensure_oof_artifacts(data, X, groups, cfg, run, output_dir)
                    ensure_shap_artifacts(data, X, cfg, run, output_dir)
                    save_run_metrics(output_dir, run, cfg)
                    log_progress(f"Skipping completed run: {run['name']}")
                else:
                    train_run(data, X, groups, cfg, run, output_dir)
                metrics_path = output_dir / "metrics.json"
                if metrics_path.is_file():
                    tracking.log_metrics(json.loads(metrics_path.read_text(encoding="utf-8")))
                # Keep the model and other bulky training outputs in the
                # analysis folder. MLflow receives only reproducibility and
                # inspection artifacts.
                tracking.log_artifacts(output_dir / "predictions", artifact_path="predictions")
                if (output_dir / "plots").is_dir():
                    tracking.log_artifacts(output_dir / "plots", artifact_path="plots")
                if tracking.run_id:
                    log_progress(f"MLflow run {tracking.run_id}: {run['name']}")
            except Exception as error:
                if output_dir.exists() and not (output_dir / "COMPLETE.json").exists():
                    save_json(output_dir / "FAILED.json", {"error": repr(error)})
                raise
