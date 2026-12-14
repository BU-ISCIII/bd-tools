"""Persist training metadata, cross-validation records and run summaries."""
from __future__ import annotations

import json
import os
import stat
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import numpy as np


def log_progress(message):
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[{timestamp}] {message}", flush=True)


def log_pipeline_trace(pipeline, context, *, rows=None):
    """Log the fitted preprocessing decisions in a compact, reproducible form."""
    steps = getattr(pipeline, "named_steps", {})
    columns_step = steps.get("columns")
    input_features = list(getattr(columns_step, "columns", []))
    preprocessor = steps.get("preprocess")
    correlation = steps.get("correlation_filter")
    model = steps.get("model")
    if preprocessor is None:
        log_progress(f"{context} PREPROCESS unavailable; fitted steps={list(steps)}")
        return

    dropped_missing = list(dict.fromkeys(getattr(preprocessor, "dropped_missing_features_", [])))
    numeric = getattr(preprocessor, "numeric_pipeline_", None)
    numeric_method = getattr(numeric, "impute_numeric", "none")
    categorical_method = getattr(preprocessor, "impute_categorical", "none")
    numeric_missing = int(getattr(preprocessor, "numeric_missing_count_", 0))
    categorical_missing = int(getattr(preprocessor, "categorical_missing_count_", 0))
    transformed_features = list(getattr(preprocessor, "feature_names_out_", []))
    dropped_corr = list(dict.fromkeys(getattr(correlation, "dropped_features_", []))) if correlation else []
    iqr_counts = getattr(numeric, "iqr_replaced_counts_", {}) if numeric else {}
    iqr_rows = int(sum(iqr_counts.values()))

    log_progress(
        f"{context} PREPROCESS complete: input_features={len(input_features)}, "
        f"numeric={len(getattr(preprocessor, 'numeric_columns_', []))}, "
        f"categorical={len(getattr(preprocessor, 'categorical_columns_', []))}, "
        f"output_features={len(transformed_features)}"
        + (f", rows={rows}" if rows is not None else "")
    )
    log_progress(
        f"{context} FEATURE_DROP missingness: threshold="
        f"{getattr(preprocessor, 'max_feature_missing_fraction', None)}, "
        f"count={len(dropped_missing)}, features={dropped_missing or 'none'}"
    )
    log_progress(
        f"{context} FEATURE_DROP correlation: enabled="
        f"{getattr(correlation, 'enabled', False) if correlation else False}, "
        f"threshold={getattr(correlation, 'threshold', None) if correlation else None}, "
        f"mode={getattr(correlation, 'mode', None) if correlation else None}, "
        f"count={len(dropped_corr)}, features={dropped_corr or 'none'}"
    )
    log_progress(
        f"{context} OUTLIER handling: method={getattr(numeric, 'iqr_outlier_handling', 'none') if numeric else 'none'}, "
        f"replaced_values={iqr_rows}, features="
        f"{[feature for feature, count in iqr_counts.items() if count] or 'none'}"
    )
    log_progress(
        f"{context} IMPUTATION complete: numeric_method={numeric_method}, "
        f"numeric_missing_values={numeric_missing}, categorical_method={categorical_method}, "
        f"categorical_missing_values={categorical_missing}"
    )
    log_progress(
        f"{context} MODEL fit complete: estimator={model.__class__.__name__ if model is not None else 'unknown'}"
    )


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, indent=2, default=str) + "\n"
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        mode = stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o664
        os.chmod(temporary, mode)
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise


def save_fold_assignments(path, folds, X):
    from bacthecom.episode_identity import attach_episode_ids

    frame = pd.DataFrame([
        {"row_index": int(X.index[index]), "fold": fold}
        for fold, (_, validation) in enumerate(folds)
        for index in validation
    ])
    attach_episode_ids(frame, X).to_csv(path, index=False)


def save_train_test_assignments(path, X, y, groups, train_indices, test_indices, cohorts=None):
    """Persist the immutable development/test partition and its balance."""
    from bacthecom.episode_identity import attach_episode_ids

    cohorts = (pd.Series("all", index=X.index) if cohorts is None else pd.Series(cohorts, index=X.index))
    rows = []
    for partition, indices in (("development", train_indices), ("test", test_indices)):
        for index in np.asarray(indices, dtype=int):
            rows.append({
                "row_index": int(X.index[index]),
                "partition": partition,
                "group": str(pd.Series(groups).iloc[index]),
                "hospital": str(cohorts.iloc[index]),
                "target": y.iloc[index],
            })
    frame = pd.DataFrame(rows)
    attach_episode_ids(frame, X).to_csv(path, index=False)


def save_fold_balance(path, folds, X, y, groups, cohorts=None):
    """Summarize row, patient-group and outcome balance by hospital and fold."""
    if cohorts is None:
        cohorts = pd.Series("all", index=X.index)
    binary_target = set(pd.Series(y).dropna().unique().tolist()) <= {0, 1}
    rows = []
    for fold_number, (train_indices, validation_indices) in enumerate(folds):
        for partition, indices in (("train", train_indices), ("validation", validation_indices)):
            selected = np.asarray(indices, dtype=int)
            hospitals = pd.Series(cohorts).iloc[selected].astype("string").fillna("<missing>")
            targets = pd.Series(y).iloc[selected].reset_index(drop=True)
            patient_groups = pd.Series(groups).iloc[selected].reset_index(drop=True)
            for hospital in sorted(hospitals.unique().tolist(), key=str):
                mask = hospitals.reset_index(drop=True).eq(hospital).to_numpy()
                group_values = patient_groups.iloc[np.flatnonzero(mask)]
                target_values = targets.iloc[np.flatnonzero(mask)]
                rows.append({
                    "fold": fold_number,
                    "partition": partition,
                    "hospital": str(hospital),
                    "rows": int(mask.sum()),
                    "patient_groups": int(group_values.nunique()),
                    "positive_cases": int((target_values == 1).sum()) if binary_target else None,
                    "prevalence": float((target_values == 1).mean()) if binary_target and len(target_values) else None,
                    "mean_target": float(pd.to_numeric(target_values, errors="coerce").mean()) if not binary_target else None,
                })
    pd.DataFrame(rows).to_csv(path, index=False)


def save_training_predictions(path, X, y, prediction, binary, threshold, threshold_doc=None):
    from bacthecom.episode_identity import EPISODE_KEYS, attach_episode_ids

    frame = pd.DataFrame({"row_index": X.index, "target": y.to_numpy(), "prediction": prediction})
    if binary:
        frame["threshold_0_5"] = 0.5
        frame["prediction_label_0_5"] = (prediction >= 0.5).astype(int)
        if threshold is not None:
            frame["threshold_fixed"] = float(threshold)
            frame["prediction_label"] = (prediction >= threshold).astype(int)
        if threshold_doc:
            f1_threshold = float(threshold_doc["optimal_f1"]["threshold"])
            recall_threshold = float(threshold_doc["target_recall"]["threshold"])
            if "youden" in threshold_doc:
                youden_threshold = float(threshold_doc["youden"]["threshold"])
                frame["threshold_youden"] = youden_threshold
                frame["prediction_label_youden"] = (prediction >= youden_threshold).astype(int)
            frame["threshold_optimal_f1"] = f1_threshold
            frame["prediction_label_optimal_f1"] = (prediction >= f1_threshold).astype(int)
            frame["threshold_target_recall"] = recall_threshold
            frame["prediction_label_target_recall"] = (prediction >= recall_threshold).astype(int)
    for column in dict.fromkeys([*EPISODE_KEYS, "episode_id"]):
        if column in X:
            frame[column] = X[column].to_numpy()
    attach_episode_ids(frame, X).to_csv(path, index=False)
    if binary and threshold_doc:
        save_threshold_variants(path, frame, threshold_doc)


def save_threshold_variants(prediction_path, frame, threshold_doc):
    """Write explicit decision files for both selected thresholds."""
    from pathlib import Path

    prediction_path = Path(prediction_path)
    source = (
        "oof" if prediction_path.stem == "oof_predictions"
        else "test" if prediction_path.stem == "test_predictions"
        else "training"
    )
    output_dir = prediction_path.parent / "threshold_variants" / source
    output_dir.mkdir(parents=True, exist_ok=True)
    definitions = (
        ("threshold_0_5", "threshold_0_5", "prediction_label_0_5"),
        *([("youden", "youden", "prediction_label_youden")] if "youden" in threshold_doc else []),
        ("optimal_f1", "optimal_f1", "prediction_label_optimal_f1"),
        ("recall_080", "target_recall", "prediction_label_target_recall"),
    )
    identifiers = [
        column for column in frame.columns
        if column not in {"prediction", "threshold_fixed", "prediction_label",
                          "threshold_0_5", "prediction_label_0_5",
                          "threshold_optimal_f1", "prediction_label_optimal_f1",
                          "threshold_target_recall", "prediction_label_target_recall",
                          "threshold_youden", "prediction_label_youden"}
    ]
    for folder, threshold_key, label_column in definitions:
        threshold = float(
            threshold_doc.get(threshold_key, {"threshold": 0.5})["threshold"]
        )
        result = frame[identifiers].copy()
        result["prediction"] = frame["prediction"].to_numpy()
        result["decision_threshold"] = threshold
        result["prediction_label"] = frame[label_column].to_numpy()
        result.to_csv(output_dir / f"{folder}.csv", index=False)
        save_json(output_dir / f"{folder}.json", {
            "threshold": threshold,
            "threshold_source": threshold_doc.get("threshold_source"),
            "selection": threshold_key,
            "requested_recall": threshold_doc.get("target_recall", {}).get("requested_recall")
                if threshold_key == "target_recall" else None,
            "model_artifact": "../../../full_model.joblib" if source in {"training", "test"} else None,
            "parameters_shared_with_other_threshold_variant": True,
        })


def save_run_summary(out, cfg, run, rows, groups, params, dropped_missing_target_rows=0, optimization=None, holdout=None):
    binary = run["benchmark"]["target"]["task_type"] == "binary"
    artifacts = {
        "metrics": "metrics.json",
        "full_model": "full_model.joblib",
        "class_balance": "class_balance.json",
        "insample_predictions": "predictions/insample_predictions.csv",
        "oof_predictions": "predictions/oof_predictions.csv",
        "test_predictions": "predictions/test_predictions.csv",
        "development_test_split": "predictions/development_test_split.csv",
        "holdout_balance": "predictions/holdout_balance.json",
        "optuna": "predictions/optuna.db",
        "rfecv_history": "predictions/rfecv_history.json",
        "optimization_summary": "predictions/optimization_summary.json",
        "optuna_trials": "predictions/trials.csv",
        "fold_balance": "predictions/fold_balance.csv",
        "preprocessing_audit": "predictions/preprocessing_audit/",
        "shap": "predictions/shap/",
        "shap_development": "predictions/shap/shap_development/",
        "shap_validation": "predictions/shap/shap_validation/",
        "shap_test": "predictions/shap/shap_test/",
    }
    if binary:
        artifacts["thresholds"] = "predictions/thresholds.json"
    save_json(out / "run_config.json", {
        "configuration": cfg,
        "run": run,
        "rows_used": int(rows),
        "groups_used": int(groups),
        "dropped_missing_target_rows": int(dropped_missing_target_rows),
        "training_mode": "development_grouped_cv_test_holdout",
        "final_model_fit_on": "all development rows only",
        "holdout": holdout or {},
        "preprocessing": run["benchmark"]["feature_policy"],
        "best_params": params,
    })
    save_json(out / "summary.json", {
        "schema_version": 1, "status": "complete", "run": run["name"], "mode": "FULL",
        "target": run["target"], "target_type": run["benchmark"]["target"]["task_type"],
        "algorithm": run["algorithm"], "rows_used": int(rows), "groups_used": int(groups),
        "holdout": holdout or {},
        "best_params": params,
        "hospital": run["benchmark"].get("hospital", "all"),
        "evaluation_scope": "grouped_cv_for_model_selection_plus_one_untouched_test_holdout",
        "optimization": optimization or {},
        "artifacts": artifacts,
    })

