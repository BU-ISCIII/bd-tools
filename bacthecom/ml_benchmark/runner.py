"""Benchmark runner for train-fitted model pipelines."""

from __future__ import annotations

import json
import shutil
from dataclasses import asdict
from fnmatch import fnmatch
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import joblib
from sklearn.base import clone
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    fbeta_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GroupKFold, KFold, StratifiedGroupKFold, StratifiedKFold, train_test_split,
)
from bacthecom.modelling.thresholds import binary_metrics, select_thresholds
from bacthecom.modelling.preprocessing_audit import save_preprocessing_audit

from .feature_views import resolve_feature_view
from .pipeline import infer_column_types
from .reporting import job_output_dir, write_diagnostics_manifest, write_job_summary
from .resources import configure_resources
from .types import BenchmarkConfig, BenchmarkJob, DiagnosticResult, PipelineBuildResult
from bacthecom.tracking import TrackingSession


SUPPORTED_TRAINING_MODELS = {
    "dummy_uniform",
    "dummy_stratified",
    "dummy_prior",
    "random_forest",
    "random_forest_calibrated",
    "xgboost",
    "xgboost_calibrated",
    "logistic",
    "logistic_calibrated",
    "logistic_qcut_only",
    "catboost",
    "catboost_calibrated",
    "lightgbm",
    "lightgbm_calibrated",
    "lightgbm_qcut_only",
    "elastic_net_regression",
    "neural_network",
    "neural_network_calibrated",
    "svm",
    "svm_calibrated",
}


def _model_task_type(job: BenchmarkJob) -> str:
    return "binary" if job.target.task_type == "conditional_binary" else job.target.task_type


def get_output_dir(config: BenchmarkConfig) -> Path:
    return Path(config.raw.get("output_dir", "outputs/ml_benchmark"))


def _feature_selection_cache_dir(config: BenchmarkConfig) -> str:
    return str(get_output_dir(config) / "feature_selection_cache")


def _resolve_categorical_columns(
    data_config: dict[str, Any], data_path: Path, config_path: Path
) -> list[str] | None:
    """Load predictor categorical types from the preprocessing feature report."""
    source = data_config.get("categorical_columns_source")
    if source not in {"auto", True}:
        return data_config.get("categorical_columns")

    report_value = data_config.get("feature_categories_csv", "auto")
    if report_value == "auto":
        report_path = data_path.parent / "report" / "tables" / "feature_categories.csv"
    else:
        report_path = Path(str(report_value))
        if not report_path.is_absolute():
            report_path = config_path.parent / report_path
    if not report_path.is_file():
        raise FileNotFoundError(
            "Dynamic categorical-column source was enabled, but the feature "
            f"category report was not found: {report_path}"
        )

    categories = pd.read_csv(report_path, usecols=["feature", "type", "is_predictor"])
    predictor = categories["is_predictor"].astype("string").str.casefold().eq("true")
    # Binary predictors are already represented by one indicator column in
    # the preprocessed cohort (for example demencia: 0/1). Only genuine
    # multi-level categorical predictors should enter one-hot encoding.
    categorical_types = {"categorical"}
    columns = categories.loc[
        predictor & categories["type"].astype("string").str.casefold().isin(categorical_types),
        "feature",
    ].dropna().astype(str).str.strip()
    return [column for column in columns.tolist() if column]


def _feature_selection_cache_key(job: BenchmarkJob) -> str:
    # Deliberately excludes feature_set.name/max_features so top-N caps reuse
    # the same train-fitted SHAP-RFECV ranking.
    return "__".join(
        [
            job.target.name,
            job.model_name,
            job.feature_policy.name,
            job.feature_view.name,
            "shap_rfecv",
            job.encoder_architecture,
            job.representation_strategy,
            str(job.latent_dimension),
            str(job.corruption_rate),
            str(job.missingness_mask),
        ]
    )


def _write_feature_selection_cache_index(base_output_dir: Path) -> Path | None:
    cache_dir = base_output_dir / "feature_selection_cache"
    cache_files = sorted(cache_dir.glob("*.json"))
    if not cache_files:
        return None

    rows = []
    for path in cache_files:
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            rows.append({"cache_file": str(path), "status": "invalid_json"})
            continue
        metadata = payload.get("metadata", {})
        rows.append(
            {
                "cache_file": str(path),
                "status": "ok",
                "ranking_feature_count": len(payload.get("ranking_features", [])),
                "ranking_importance_count": len(
                    payload.get("ranking_importances", [])
                ),
                "history_rounds": len(payload.get("history", [])),
                "best_score": payload.get("best_score"),
                "best_feature_count": payload.get("best_feature_count"),
                "schema_version": metadata.get(
                    "schema_version", payload.get("schema_version")
                ),
                "input_feature_count": metadata.get("input_feature_count"),
                "selector_rows": metadata.get("selector_rows"),
                "cv_splits": metadata.get("cv_splits"),
                "step_fraction": metadata.get("step_fraction"),
                "min_features_to_select": metadata.get("min_features_to_select"),
                "max_features_cap": metadata.get("max_features_cap"),
                "max_shap_rows": metadata.get("max_shap_rows"),
                "max_selector_rows": metadata.get("max_selector_rows"),
                "selector_estimator": metadata.get("selector_estimator"),
                "selector_estimator_params": json.dumps(
                    metadata.get("selector_estimator_params", {}),
                    sort_keys=True,
                ),
            }
        )
    path = base_output_dir / "feature_selection_cache_index.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def build_pipeline_contract(
    config: BenchmarkConfig,
    job: BenchmarkJob,
    feature_frame: Any,
    model_params: dict[str, Any] | None = None,
) -> PipelineBuildResult:
    from .models import get_model_registry
    from .pipeline import build_benchmark_pipeline, infer_column_types

    registry = get_model_registry()
    if job.model_name not in registry:
        raise ValueError(f"Unknown model '{job.model_name}'.")
    feature_frame = _apply_policy_drops(feature_frame, job)
    numeric_columns, categorical_columns = infer_column_types(
        feature_frame,
        config.raw.get("data", {}).get("categorical_columns"),
    )
    shap_rfecv = config.feature_selection.shap_rfecv
    return build_benchmark_pipeline(
        job=job,
        model_spec=registry[job.model_name],
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        max_feature_missing_fraction=job.feature_policy.max_feature_missing_fraction,
        random_state=config.split.random_state,
        n_jobs=configure_resources(
            int(config.raw.get("compute", {}).get("default_n_jobs", 1))
        ).n_jobs,
        model_params=model_params,
        feature_selection=shap_rfecv,
        feature_selection_estimator_params=_selector_params_for_model(
            shap_rfecv.selector_estimator_params,
            job.model_name,
        ),
        feature_selection_cache_dir=(
            _feature_selection_cache_dir(config)
            if config.feature_selection.cache_enabled
            else None
        ),
        feature_selection_cache_key=_feature_selection_cache_key(job),
        autoencoder_options=config.raw.get("autoencoder", {}),
    )


def _selector_params_for_model(
    selector_estimator_params: dict[str, dict[str, Any]],
    model_name: str,
) -> dict[str, Any]:
    if model_name in selector_estimator_params:
        return selector_estimator_params[model_name]
    for base_name in ("logistic", "catboost", "lightgbm", "random_forest", "xgboost"):
        if model_name.startswith(base_name):
            return selector_estimator_params.get(base_name, {})
    return {}


def _tune_hyperparameters(
    config: BenchmarkConfig,
    job: BenchmarkJob,
    prepared: Dict[str, Any],
    split_data: Dict[str, Any],
) -> Dict[str, Any]:
    tuning = config.tuning
    output_dir = job_output_dir(
        get_output_dir(config), job, config.raw.get("job_context")
    )
    base_result = {
        "best_params": {},
        "files": [],
        "summary": {
            "enabled": tuning.enabled,
            "status": "disabled",
            "best_params": {},
        },
    }
    if not tuning.enabled:
        return base_result
    if tuning.models and job.model_name not in set(tuning.models):
        base_result["summary"].update(
            {"status": "skipped_model", "configured_models": tuning.models}
        )
        return base_result

    from .models import get_model_registry

    model_spec = get_model_registry()[job.model_name]
    if model_spec.suggest_params is None:
        base_result["summary"].update({"status": "no_search_space"})
        return base_result

    output_dir.mkdir(parents=True, exist_ok=True)
    best_params_path = output_dir / "best_params.json"
    trials_path = output_dir / "tuning_trials.csv"
    study_path = output_dir / "optuna_study.db"
    study_name = config.raw.get("job_context", {}).get("job_slug", job.slug)
    legacy_study_path = get_output_dir(config) / "optuna_studies" / f"{study_name}.db"
    if legacy_study_path.exists() and not study_path.exists():
        shutil.copy2(legacy_study_path, study_path)
    report_paths = _optuna_report_paths(output_dir)
    metric = _tuning_metric(config, job)
    direction = _tuning_direction(config, metric)

    try:
        import optuna
    except ImportError as exc:
        raise RuntimeError(
            "Optuna tuning is enabled, but optuna is not installed."
        ) from exc

    if tuning.reuse_existing and best_params_path.exists():
        best_payload = json.loads(best_params_path.read_text(encoding="utf-8"))
        report_files = []
        report_status = {}
        if study_path.exists():
            study = optuna.load_study(
                study_name=study_name,
                storage=f"sqlite:///{study_path}",
            )
            report_files, report_status = _write_optuna_html_reports(
                study,
                report_paths,
            )
        return {
            "best_params": best_payload.get("best_params", {}),
            "files": [str(best_params_path), str(trials_path), *report_files],
            "summary": {
                "enabled": True,
                "status": "cached_result",
                "metric": best_payload.get("metric", metric),
                "direction": best_payload.get("direction", direction),
                "best_value": best_payload.get("best_value"),
                "best_params": best_payload.get("best_params", {}),
                "study_file": str(study_path),
                "best_params_file": str(best_params_path),
                "trials_file": str(trials_path),
                "html_reports": report_files,
                "html_report_status": report_status,
                "validation_scope": best_payload.get(
                    "validation_scope",
                    "training_subset_only",
                ),
                "held_out_test_used": best_payload.get("held_out_test_used", False),
            },
        }

    storage = f"sqlite:///{study_path}" if tuning.storage == "sqlite" else None
    study = optuna.create_study(
        study_name=study_name,
        direction=direction,
        storage=storage,
        load_if_exists=True,
    )
    completed_trials = [
        trial for trial in study.trials if trial.state == optuna.trial.TrialState.COMPLETE
    ]
    remaining_trials = max(0, tuning.n_trials - len(completed_trials))

    def objective(trial):
        params = model_spec.suggest_params(trial, _model_task_type(job))
        pipeline = build_pipeline_contract(config, job, prepared["X"], params).pipeline
        return _tuning_cv_score(
            config=config,
            job=job,
            pipeline=pipeline,
            X=split_data["X_train"],
            y=split_data["y_train"],
            cohort_values=split_data.get("cohort_train"),
            groups=split_data.get("groups_train"),
            sample_weight=split_data["sample_weight_train"],
            metric=metric,
        )

    if remaining_trials:
        study.optimize(
            objective,
            n_trials=remaining_trials,
            timeout=tuning.timeout_seconds,
            show_progress_bar=False,
        )

    trials = study.trials_dataframe(attrs=("number", "value", "state", "params"))
    trials.to_csv(trials_path, index=False)
    report_files, report_status = _write_optuna_html_reports(study, report_paths)
    best_payload = {
        "metric": metric,
        "direction": direction,
        "best_value": study.best_value,
        "best_params": study.best_params,
        "study_name": study.study_name,
        "study_file": str(study_path),
        "n_trials_requested": tuning.n_trials,
        "n_trials_total": len(study.trials),
        "cv_splits": tuning.cv_splits,
        "validation_scope": "training_subset_only",
        "held_out_test_used": False,
        "html_reports": report_files,
        "html_report_status": report_status,
    }
    best_params_path.write_text(json.dumps(best_payload, indent=2), encoding="utf-8")
    return {
        "best_params": study.best_params,
        "files": [str(best_params_path), str(trials_path), *report_files],
        "summary": {
            "enabled": True,
            "status": "completed" if remaining_trials else "cached_study",
            **best_payload,
            "best_params_file": str(best_params_path),
            "trials_file": str(trials_path),
            "html_reports": report_files,
            "html_report_status": report_status,
        },
    }


def _optuna_report_paths(output_dir: Path) -> dict[str, Path]:
    return {
        "optimization_history": output_dir / "optuna_optimization_history.html",
        "param_importances": output_dir / "optuna_param_importances.html",
        "slice": output_dir / "optuna_slice.html",
    }


def _write_optuna_html_reports(study, report_paths: dict[str, Path]) -> tuple[list[str], dict[str, str]]:
    try:
        from optuna.visualization import (
            plot_optimization_history,
            plot_param_importances,
            plot_slice,
        )
    except Exception as exc:
        return [], {"status": f"visualization_unavailable: {exc}"}

    completed_trials = [
        trial
        for trial in study.trials
        if getattr(trial.state, "name", "") == "COMPLETE"
    ]
    if not completed_trials:
        return [], {"status": "no_completed_trials"}

    plotters = {
        "optimization_history": plot_optimization_history,
        "param_importances": plot_param_importances,
        "slice": plot_slice,
    }
    files = []
    status = {}
    for name, plotter in plotters.items():
        path = report_paths[name]
        try:
            fig = plotter(study)
            fig.write_html(path)
        except Exception as exc:
            status[name] = f"failed: {exc}"
            continue
        files.append(str(path))
        status[name] = "written"
    return files, status


def _tuning_metric(config: BenchmarkConfig, job: BenchmarkJob) -> str:
    if config.tuning.metric:
        return config.tuning.metric
    if job.target.main_metric:
        return job.target.main_metric
    return "roc_auc" if _model_task_type(job) == "binary" else "f1_macro"


def _tuning_direction(config: BenchmarkConfig, metric: str) -> str:
    if config.tuning.direction in {"maximize", "minimize"}:
        return config.tuning.direction
    lower_is_better = {
        "log_loss", "mae", "mean_absolute_error", "mse", "rmse",
        "root_mean_squared_error",
    }
    return "minimize" if metric in lower_is_better else "maximize"


def _tuning_cv_score(
    *,
    config: BenchmarkConfig,
    job: BenchmarkJob,
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    cohort_values: pd.Series | None,
    groups: pd.Series | None,
    sample_weight: pd.Series | None,
    metric: str,
) -> float:
    splitter = _build_splitter(
        config,
        y,
        cohort_values=cohort_values,
        cv_splits=config.tuning.cv_splits,
        task_type=_model_task_type(job),
        groups=groups,
    )
    scores = []
    strata = _joint_strata(y, cohort_values, _model_task_type(job))
    split_iter = splitter.split(X, strata, groups) if groups is not None else splitter.split(X, strata)
    for train_idx, validation_idx in split_iter:
        estimator = clone(pipeline)
        fit_params = {}
        if sample_weight is not None:
            fit_params["model__sample_weight"] = sample_weight.iloc[train_idx]
        estimator.fit(X.iloc[train_idx], y.iloc[train_idx], **fit_params)
        y_true = y.iloc[validation_idx].reset_index(drop=True)
        y_pred = pd.Series(
            np.asarray(estimator.predict(X.iloc[validation_idx])).ravel()
        ).reset_index(drop=True)
        proba = (
            _predict_proba(estimator, X.iloc[validation_idx])
            if _model_task_type(job) != "continuous"
            else None
        )
        metrics = _aggregate_metrics(
            y_true=y_true,
            y_pred=y_pred,
            proba=proba,
            classes=_estimator_classes(estimator),
            task_type=_model_task_type(job),
            positive_label=job.target.positive_label,
        )
        if metric not in metrics:
            raise ValueError(
                f"Tuning metric '{metric}' was not computed for job '{job.slug}'."
            )
        scores.append(metrics[metric])
    return float(np.mean(scores))


def run_job(config: BenchmarkConfig, job: BenchmarkJob, *, dry_run: bool = False) -> Dict[str, Any]:
    """Run one benchmark job and mirror it to MLflow when configured."""
    output_dir = job_output_dir(
        get_output_dir(config), job, config.raw.get("job_context")
    )
    tags = {
        "workflow": "benchmark",
        "run_role": "combination",
        "job": job.slug,
        "combination_name": job.slug,
        "target": job.target.name,
        "model": job.model_name,
        "hospital": str(config.raw.get("data", {}).get("hospital_filter", "all")),
        "feature_view": job.feature_view.name,
        "feature_set": job.feature_set.name,
        "imputation": job.feature_policy.impute_numeric,
        "oversampling": job.oversampling,
        "validation_strategy": config.split.strategy,
        "cv_splits": config.split.cv_splits,
        "random_seed": config.split.random_state,
        "benchmark_run_id": output_dir.parents[2].name if len(output_dir.parents) > 2 else output_dir.parent.name,
        "benchmark_output_dir": str(get_output_dir(config)),
        "summary_path": str(output_dir / "summary.json"),
        "config_path": str(config.path),
    }
    with TrackingSession(
        config,
        job.slug,
        params=asdict(job),
        tags=tags,
    ) as tracking:
        try:
            result = _run_job(config, job, dry_run=dry_run)
        except ValueError as error:
            # A small hospital/target subset can become impossible to
            # evaluate after the patient-grouped holdout. Do not turn that
            # expected data limitation into a failed Slurm array task.
            message = str(error)
            if "Need at least two patient groups per target/hospital stratum" not in message:
                raise
            resources = configure_resources(
                int(config.raw.get("compute", {}).get("default_n_jobs", 1))
            )
            diagnostics = [DiagnosticResult(
                name="stratified_grouped_cv",
                status="not_applicable",
                message=message,
                metadata={
                    "reason": "insufficient patient groups in at least one target/hospital stratum",
                    "hospital": config.raw.get("data", {}).get("hospital_filter", "all"),
                },
            )]
            write_diagnostics_manifest(output_dir, diagnostics)
            write_job_summary(
                output_dir,
                job=job,
                status="not_applicable",
                resources=resources,
                diagnostic_results=diagnostics,
            )
            tracking.set_tag("status", "not_applicable")
            tracking.set_tag("skip_reason", "insufficient_patient_groups_for_stratified_cv")
            result = {
                "job": job.slug,
                "status": "not_applicable",
                "output_dir": str(output_dir),
                "resources": asdict(resources),
            }
        tracking.log_params({
            "job": asdict(job),
            "config": config.raw,
            "model_parameters": result.get("model_parameters", {}),
            "dataset_summary": result.get("dataset_summary", {}),
            "tuning": result.get("tuning", {}),
            "threshold_selection": result.get("threshold_selection", {}),
            "resources": result.get("resources", {}),
        })
        tracking_data_path = config.raw.get("data", {}).get("input_csv") or config.raw.get("data", {}).get("path", "")
        tracking_data_path = Path(tracking_data_path)
        tracking.log_benchmark_context(
            config,
            job=asdict(job),
            output_dir=output_dir,
            data_path=(
                tracking_data_path
                if tracking_data_path.is_absolute()
                else config.path.parent / tracking_data_path
            ),
            dataset_summary=result.get("dataset_summary"),
        )
        tracking.log_metrics(result.get("metrics", {}))
        tracking.log_benchmark_fold_metrics(output_dir)
        tracking.log_benchmark_artifacts(output_dir)
        fitted_pipeline = result.pop("fitted_pipeline", None)
        tracking.log_model(
            fitted_pipeline,
            input_columns=result.get("input_columns"),
            input_dtypes=result.get("input_dtypes"),
        )
        result.pop("input_columns", None)
        result.pop("input_dtypes", None)
        for internal_key in ("model_parameters", "dataset_summary", "tuning", "threshold_selection", "resources"):
            result.pop(internal_key, None)
        if tracking.run_id:
            result["mlflow_run_id"] = tracking.run_id
        return result


def _run_job(config: BenchmarkConfig, job: BenchmarkJob, *, dry_run: bool = False) -> Dict[str, Any]:
    resources = configure_resources(
        int(config.raw.get("compute", {}).get("default_n_jobs", 1))
    )
    output_dir = job_output_dir(
        get_output_dir(config), job, config.raw.get("job_context")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if dry_run:
        diagnostics = [
            DiagnosticResult(
                name="job_contract",
                status="planned",
                message="Dry run only; no model was fitted.",
            )
        ]
        write_diagnostics_manifest(output_dir, diagnostics)
        write_job_summary(
            output_dir,
            job=job,
            status="planned",
            resources=resources,
            diagnostic_results=diagnostics,
        )
        return {"job": job.slug, "status": "planned", "output_dir": str(output_dir)}

    if job.model_name not in SUPPORTED_TRAINING_MODELS:
        diagnostics = [
            DiagnosticResult(
                name="training",
                status="not_implemented",
                message=(
                    "Training is currently implemented for dummy, logistic, SVM, Elastic Net, neural network, "
                    f"CatBoost, and LightGBM jobs only. Received model='{job.model_name}'."
                ),
            )
        ]
        write_diagnostics_manifest(output_dir, diagnostics)
        write_job_summary(
            output_dir,
            job=job,
            status="not_implemented",
            resources=resources,
            diagnostic_results=diagnostics,
        )
        return {
            "job": job.slug,
            "status": "not_implemented",
            "output_dir": str(output_dir),
        }

    prepared = _prepare_job_data(config, job)
    if job.oversampling == "smotenc" and job.model_name.startswith("dummy"):
        message = "SMOTENC is not applicable to dummy baseline models."
        diagnostics = [DiagnosticResult(name="oversampling", status="not_applicable", message=message)]
        write_diagnostics_manifest(output_dir, diagnostics)
        write_job_summary(output_dir, job=job, status="not_applicable",
                          resources=resources, diagnostic_results=diagnostics)
        return {"job": job.slug, "status": "not_applicable", "output_dir": str(output_dir)}
    if job.oversampling == "smotenc" and prepared["sample_weight"] is not None:
        raise ValueError("SMOTENC runs cannot be combined with a configured sample-weight column")
    if job.oversampling == "smotenc":
        _, categorical_columns = infer_column_types(
            prepared["X"],
            config.raw.get("data", {}).get("categorical_columns"),
        )
        if not categorical_columns:
            message = "SMOTENC requires at least one categorical predictor in this job's selected feature view."
            diagnostics = [DiagnosticResult(
                name="oversampling", status="not_applicable", message=message,
                metadata={
                    "numeric_columns": len(infer_column_types(
                        prepared["X"], config.raw.get("data", {}).get("categorical_columns")
                    )[0]),
                    "categorical_columns": 0,
                    "selected_features": list(prepared["X"].columns),
                },
            )]
            write_diagnostics_manifest(output_dir, diagnostics)
            write_job_summary(output_dir, job=job, status="not_applicable",
                              resources=resources, diagnostic_results=diagnostics)
            return {"job": job.slug, "status": "not_applicable", "output_dir": str(output_dir)}
    split_data = _split_train_test(config, prepared, _model_task_type(job))
    tuning_result = _tune_hyperparameters(config, job, prepared, split_data)
    build_result = build_pipeline_contract(
        config,
        job,
        prepared["X"],
        model_params=tuning_result["best_params"],
    )
    cv_results, predictions = _cross_validate_job(
        config=config,
        job=job,
        pipeline=build_result.pipeline,
        X=split_data["X_train"],
        y=split_data["y_train"],
        cohort_values=split_data.get("cohort_train"),
        patient_groups=split_data.get("groups_train"),
        sample_weight=split_data["sample_weight_train"],
        synthetic_output_dir=output_dir / "synthetic_episodes" / "cross_validation",
        episode_identifiers=prepared["episode_identifiers"],
    )
    validation_metrics = _aggregate_metrics(
        y_true=predictions["y_true"],
        y_pred=predictions["y_pred"],
        proba=_prediction_probabilities(predictions),
        classes=split_data["classes"],
        task_type=_model_task_type(job),
        positive_label=job.target.positive_label,
    )
    threshold_report = None
    if _model_task_type(job) == "binary" and set(split_data["classes"]) == {0, 1}:
        positive_label = 1 if job.target.positive_label is None else job.target.positive_label
        score_column = _probability_column_for_label(predictions.columns, positive_label)
        if score_column is None:
            raise ValueError(
                f"Validation predictions are missing positive-class scores for label {positive_label!r}"
            )
        requested_recall = float(config.raw.get("threshold_selection", {}).get("target_recall", 0.80))
        selected = select_thresholds(
            predictions["y_true"].to_numpy(), predictions[score_column].to_numpy(),
            target_recall=requested_recall,
        )
        threshold_report = {
            "schema_version": 1,
            "threshold_source": "training_subset_grouped_cv_predictions",
            "independent_performance_estimate": False,
            "test_set_used_for_selection": False,
            "youden": selected["youden"],
            "optimal_f1": selected["optimal_f1"],
            "target_recall": selected["target_recall"],
            "requested_recall": requested_recall,
        }
    test_metrics, test_predictions, final_estimator = _fit_and_evaluate_test(
        job=job,
        pipeline=build_result.pipeline,
        X_train=split_data["X_train"],
        y_train=split_data["y_train"],
        X_test=split_data["X_test"],
        y_test=split_data["y_test"],
        sample_weight_train=split_data["sample_weight_train"],
        synthetic_output_path=output_dir / "synthetic_episodes" / "test_training_fit.csv",
        episode_identifiers=prepared["episode_identifiers"],
    )
    training_pred = pd.Series(
        np.asarray(final_estimator.predict(split_data["X_train"])).ravel(),
        index=split_data["X_train"].index,
    )
    training_proba = (
        _predict_proba(final_estimator, split_data["X_train"])
        if _model_task_type(job) != "continuous" else None
    )
    training_metrics = _aggregate_metrics(
        y_true=split_data["y_train"],
        y_pred=training_pred,
        proba=training_proba,
        classes=_estimator_classes(final_estimator),
        task_type=_model_task_type(job),
        positive_label=job.target.positive_label,
    )
    if threshold_report is not None:
        positive_label = 1 if job.target.positive_label is None else job.target.positive_label
        score_column = _probability_column_for_label(test_predictions.columns, positive_label)
        if score_column is None:
            raise ValueError(f"Test predictions are missing positive-class scores for label {positive_label!r}")
        score = test_predictions[score_column].to_numpy()
        test_predictions["threshold_fixed"] = 0.5
        test_predictions["prediction_label"] = (score >= 0.5).astype(int)
        test_metrics["fixed_0_5"] = binary_metrics(test_predictions["y_true"], score, 0.5)
        for name in ("youden", "optimal_f1", "target_recall"):
            cutoff = float(threshold_report[name]["threshold"])
            test_predictions[f"threshold_{name}"] = cutoff
            test_predictions[f"prediction_label_{name}"] = (score >= cutoff).astype(int)
            test_metrics[name] = binary_metrics(test_predictions["y_true"], score, cutoff)
        (output_dir / "thresholds.json").write_text(
            json.dumps(threshold_report, indent=2), encoding="utf-8"
        )
    metrics = {
        "training_resubstitution": training_metrics,
        "validation_cv": validation_metrics,
        "test": test_metrics,
    }
    metrics["validation_by_hospital"] = _metrics_by_hospital(
        predictions,
        split_data.get("cohort_train"),
        classes=split_data["classes"],
        task_type=_model_task_type(job),
        positive_label=job.target.positive_label,
    )
    metrics["test_by_hospital"] = _metrics_by_hospital(
        test_predictions,
        prepared.get("cohort_values"),
        classes=split_data["classes"],
        task_type=_model_task_type(job),
        positive_label=job.target.positive_label,
    )

    evaluation_files = []
    cohort_values = prepared.get("cohort_values")
    leave_one_cohort_status = "not_requested"
    output_dir.mkdir(parents=True, exist_ok=True)
    if "leave_one_cohort_out" in config.split.evaluations:
        if cohort_values is None:
            leave_one_cohort_status = "skipped_cohort_column_missing"
        elif cohort_values.nunique(dropna=True) < 2:
            leave_one_cohort_status = "skipped_fewer_than_two_hospitals"
        else:
            leave_one_cohort_status = "completed"
            cohort_train = cohort_values.loc[split_data["X_train"].index]
            patient_groups_train = split_data.get("groups_train")
            loco_results, loco_predictions = _cross_validate_job(
                config=config,
                job=job,
                pipeline=build_result.pipeline,
                X=split_data["X_train"],
                y=split_data["y_train"],
                sample_weight=split_data["sample_weight_train"],
                strategy="leave_one_cohort_out",
                groups=cohort_train,
                patient_groups=patient_groups_train,
                synthetic_output_dir=output_dir / "synthetic_episodes" / "leave_one_cohort_out",
                episode_identifiers=prepared["episode_identifiers"],
            )
            metrics["validation_leave_one_cohort_out"] = _aggregate_metrics(
                y_true=loco_predictions["y_true"],
                y_pred=loco_predictions["y_pred"],
                proba=_prediction_probabilities(loco_predictions),
                classes=split_data["classes"],
                task_type=_model_task_type(job),
                positive_label=job.target.positive_label,
            )
            loco_results.to_csv(output_dir / "leave_one_cohort_out_results.csv", index=False)
            from bacthecom.episode_identity import attach_episode_ids
            loco_predictions = attach_episode_ids(loco_predictions, prepared["episode_identifiers"])
            loco_predictions.to_csv(output_dir / "leave_one_cohort_out_predictions.csv", index=False)
            evaluation_files.extend(["leave_one_cohort_out_results.csv", "leave_one_cohort_out_predictions.csv"])

    output_dir.mkdir(parents=True, exist_ok=True)
    hospital_balance_path = output_dir / "hospital_split_balance.csv"
    _write_hospital_split_balance(
        hospital_balance_path, prepared, split_data, predictions, job
    )
    legacy_predictions = output_dir / "predictions.csv"
    if legacy_predictions.exists():
        legacy_predictions.unlink()
    cv_results.to_csv(output_dir / "cv_results.csv", index=False)
    from bacthecom.episode_identity import attach_episode_ids
    predictions = attach_episode_ids(predictions, prepared["episode_identifiers"])
    test_predictions = attach_episode_ids(test_predictions, prepared["episode_identifiers"])
    predictions.to_csv(output_dir / "validation_predictions.csv", index=False)
    test_predictions.to_csv(output_dir / "test_predictions.csv", index=False)
    if "stratified_pooled" in config.split.evaluations:
        cv_results.to_csv(output_dir / "stratified_pooled_results.csv", index=False)
        predictions.to_csv(output_dir / "stratified_pooled_predictions.csv", index=False)
        evaluation_files.extend(["stratified_pooled_results.csv", "stratified_pooled_predictions.csv"])
    audit = _build_and_write_audit(
        output_dir=output_dir,
        prepared=prepared,
        split_data=split_data,
        final_estimator=final_estimator,
        build_result=build_result,
        job=job,
    )
    model_parameters = {
        str(key): str(value)
        for key, value in final_estimator.get_params(deep=True).items()
    }
    tracking_settings = config.raw.get("tracking", {}) or {}
    model_path = None
    if tracking_settings.get("save_fitted_pipeline", False):
        model_path = output_dir / "fitted_pipeline.joblib"
        joblib.dump(final_estimator, model_path)
    dataset_summary = {
        "rows": int(len(prepared["X"])),
        "features": int(prepared["X"].shape[1]),
        "class_counts": {
            str(key): int(value)
            for key, value in prepared["y"].value_counts(dropna=False).items()
        },
        "class_prevalence": {
            str(key): float(value)
            for key, value in prepared["y"].value_counts(normalize=True, dropna=False).items()
        },
    }
    cache_index_path = _write_feature_selection_cache_index(get_output_dir(config))

    diagnostics = [
        DiagnosticResult(
            name="training",
            status="completed",
            files=[
                "cv_results.csv",
                "validation_predictions.csv",
                "test_predictions.csv",
                *evaluation_files,
                "final_features.csv",
                "imputation_report.csv",
                "correlation_matrix.csv",
                "correlation_pairs.csv",
                "shap_rfecv_history.csv",
                "shap_rfecv_selected_features.csv",
                "feature_filtering_audit.csv",
                "hospital_split_balance.csv",
                *[
                    str(path.relative_to(output_dir))
                    for path in sorted((output_dir / "synthetic_episodes").rglob("*.csv"))
                ],
                "preprocessing_audit/audit.json",
                "preprocessing_audit/missingness_by_feature.csv",
                "preprocessing_audit/missingness_by_partition.csv",
                "preprocessing_audit/constant_features.csv",
                "preprocessing_audit/correlation_matrix.csv",
                "preprocessing_audit/correlation_pairs.csv",
                "preprocessing_audit/correlated_features_dropped.csv",
                "preprocessing_audit/iqr_outlier_summary.csv",
                "preprocessing_audit/iqr_outlier_values.csv",
                "preprocessing_audit/imputation_values.csv",
                *tuning_result["files"],
                *(["thresholds.json"] if threshold_report is not None else []),
                *([str(cache_index_path)] if cache_index_path is not None else []),
            ],
            message=(
                f"Held out {len(split_data['X_test'])} test rows, then completed "
                f"{config.split.cv_splits}-fold cross-validation on "
                f"{len(split_data['X_train'])} training rows and "
                f"{prepared['X'].shape[1]} selected input columns."
            ),
            metadata={
                "pipeline_notes": build_result.notes,
                "synthetic_episode_exports": (
                    "Evaluation-fold and final train/test fit episodes are exported; tuning-trial samples are not."
                    if job.oversampling == "smotenc" else None
                ),
                "numeric_columns": len(build_result.numeric_columns),
                "categorical_columns": len(build_result.categorical_columns),
                "feature_view_selected_columns": len(prepared["feature_columns"]),
                "dropped_missing_target_rows": prepared["dropped_missing_target_rows"],
                "input_rows_before_hospital_filter": prepared["input_rows_before_hospital_filter"],
                "hospital_filter": prepared["hospital_filter"],
                "rows_after_hospital_filter": prepared["rows_after_hospital_filter"],
                "train_rows": len(split_data["X_train"]),
                "test_rows": len(split_data["X_test"]),
                "group_column": split_data.get("group_column"),
                "train_patient_groups": split_data.get("train_groups"),
                "test_patient_groups": split_data.get("test_groups"),
                "actual_test_fraction": len(split_data["X_test"]) / len(prepared["X"]),
                "threshold_selection": threshold_report,
                "audit_files": audit["files"],
                "tuning": tuning_result["summary"],
                "feature_selection_cache_index": (
                    str(cache_index_path)
                    if cache_index_path is not None
                    else None
                ),
            },
        )
    ]
    if model_path is not None:
        diagnostics[0].files.append("fitted_pipeline.joblib")
    write_diagnostics_manifest(output_dir, diagnostics)
    write_job_summary(
        output_dir,
        job=job,
        status="completed",
        resources=resources,
        metrics=metrics,
        diagnostic_results=diagnostics,
        extra={
            "job_context": config.raw.get("job_context", {}),
            "input_csv": str(config.raw.get("data", {}).get("input_csv", config.raw.get("data", {}).get("path", ""))),
            "hospital_filter": prepared["hospital_filter"],
            "hospital_filter_column": prepared["hospital_column"],
            "input_rows_before_hospital_filter": prepared["input_rows_before_hospital_filter"],
            "rows_after_hospital_filter": prepared["rows_after_hospital_filter"],
            "leave_one_cohort_out_status": leave_one_cohort_status,
            "n_rows": len(prepared["X"]),
            "train_rows": len(split_data["X_train"]),
            "test_rows": len(split_data["X_test"]),
            "group_column": split_data.get("group_column"),
            "train_patient_groups": split_data.get("train_groups"),
            "test_patient_groups": split_data.get("test_groups"),
            "actual_test_fraction": len(split_data["X_test"]) / len(prepared["X"]),
            "threshold_selection": threshold_report,
            "n_features": prepared["X"].shape[1],
            "classes": [str(value) for value in prepared["classes"]],
            "main_metric": job.target.main_metric,
            "tuning": tuning_result["summary"],
            "feature_selection_cache_index": (
                str(cache_index_path)
                if cache_index_path is not None
                else None
            ),
            "model_parameters": model_parameters,
            "dataset_summary": dataset_summary,
            "fitted_pipeline": str(model_path) if model_path else None,
            "tuning": tuning_result["summary"],
            "threshold_selection": threshold_report,
            "feature_view_resolution": {
                "selected_columns": prepared["feature_columns"],
                "excluded_columns": prepared["feature_view_resolution"].excluded_columns,
                "included_by_group": prepared[
                    "feature_view_resolution"
                ].included_by_group,
                "excluded_by_group": prepared[
                    "feature_view_resolution"
                ].excluded_by_group,
            },
            "benchmark_audit": audit["summary"],
            "evaluation_comparison": _evaluation_comparison(
                job.target.main_metric,
                metrics.get("validation_cv", {}),
                metrics.get("validation_leave_one_cohort_out", {}),
            ),
        },
    )
    return {
        "job": job.slug,
        "status": "completed",
        "metrics": metrics,
        "model_parameters": model_parameters,
        "dataset_summary": dataset_summary,
        "tuning": tuning_result["summary"],
        "threshold_selection": threshold_report,
        "fitted_pipeline": final_estimator if config.raw.get("tracking", {}).get("log_model", False) else None,
        "input_columns": list(prepared["X"].columns),
        "input_dtypes": {str(column): str(dtype) for column, dtype in prepared["X"].dtypes.items()},
        "output_dir": str(output_dir),
        "model_path": str(model_path) if model_path else None,
        "resources": asdict(resources),
    }


def _split_train_test(
    config: BenchmarkConfig, prepared: Dict[str, Any], task_type: str
) -> Dict[str, Any]:
    X = prepared["X"]
    y = prepared["y"]
    sample_weight = prepared["sample_weight"]
    indices = np.arange(len(X))
    cohorts = prepared.get("cohort_values")
    patient_groups = prepared.get("patient_groups")
    strata = (
        _joint_strata(y, cohorts, task_type)
        if config.split.stratify else None
    )
    if patient_groups is not None:
        # Use a held-out fold of patient-disjoint, target-by-hospital
        # stratified folds. Its fraction approximates test_size because groups
        # cannot be split across partitions.
        n_splits = max(2, min(10, int(round(1.0 / config.split.test_size))))
        splitter = _build_splitter(
            config, y, cv_splits=n_splits, task_type=task_type,
            cohort_values=cohorts, groups=patient_groups,
        )
        split_iter = (
            splitter.split(X, strata, patient_groups)
            if strata is not None else splitter.split(X, groups=patient_groups)
        )
        candidates = list(split_iter)
        if not candidates:
            raise ValueError("Could not create a patient-grouped train/test split")
        train_idx, test_idx = min(
            candidates,
            key=lambda pair: abs(len(pair[1]) / len(X) - config.split.test_size),
        )
    else:
        try:
            train_idx, test_idx = train_test_split(
                indices,
                test_size=config.split.test_size,
                random_state=config.split.random_state,
                shuffle=True,
                stratify=strata,
            )
        except ValueError as exc:
            if strata is not None:
                raise ValueError(f"Cannot create target-by-hospital stratified train/test split: {exc}") from exc
            raise
    train_idx = np.sort(train_idx)
    test_idx = np.sort(test_idx)
    sample_weight_train = (
        None if sample_weight is None else sample_weight.iloc[train_idx]
    )
    sample_weight_test = None if sample_weight is None else sample_weight.iloc[test_idx]
    return {
        "X_train": X.iloc[train_idx],
        "X_test": X.iloc[test_idx],
        "y_train": y.iloc[train_idx],
        "y_test": y.iloc[test_idx],
        "cohort_train": None if cohorts is None else cohorts.iloc[train_idx],
        "cohort_test": None if cohorts is None else cohorts.iloc[test_idx],
        "groups_train": None if patient_groups is None else patient_groups.iloc[train_idx],
        "groups_test": None if patient_groups is None else patient_groups.iloc[test_idx],
        "group_column": prepared.get("group_column") if patient_groups is not None else None,
        "train_groups": None if patient_groups is None else int(patient_groups.iloc[train_idx].nunique()),
        "test_groups": None if patient_groups is None else int(patient_groups.iloc[test_idx].nunique()),
        "sample_weight_train": sample_weight_train,
        "sample_weight_test": sample_weight_test,
        "classes": sorted(pd.Series(y.iloc[train_idx]).dropna().unique().tolist(), key=str),
    }


def _prepare_job_data(config: BenchmarkConfig, job: BenchmarkJob) -> Dict[str, Any]:
    data_config = config.raw.get("data", {})
    data_path = Path(data_config.get("input_csv") or data_config.get("path") or "")
    if str(data_path) in {"", "."}:
        raise ValueError("Benchmark config must define data.input_csv.")
    if not data_path.is_absolute():
        config_relative_path = config.path.parent / data_path
        if config_relative_path.exists():
            data_path = config_relative_path
    from bacthecom.episode_identity import add_episode_id
    df = pd.read_csv(data_path, dtype={"record_id": str, "episode_id": str}, low_memory=False)
    data_config["categorical_columns"] = _resolve_categorical_columns(
        data_config, data_path, config.path
    )
    # Preprocessing SQLite exports retain the source ``centro`` code, while the
    # benchmark identity contract uses the short hospital label. Derive the
    # canonical label before constructing episode_id or applying centre filters.
    if "hospital" not in df.columns and "centro" in df.columns:
        centro_to_hospital = {
            "hurs": "rs", "huryc": "ryc", "husc": "sc", "h set": "sc",
            "h u v h": "vh", "huvh": "vh", "huvr": "vr",
        }
        centro_values = df["centro"].astype("string").str.strip().str.casefold()
        df["hospital"] = centro_values.map(centro_to_hospital).fillna(centro_values)
    # Reusable generic benchmark inputs need not have cohort identity columns.
    if "record_id" in df or "episode_id" in df:
        df = add_episode_id(df, required=True)
    rows_before_hospital_filter = len(df)
    # Preprocessing cohorts use ``centro`` as the hospital identifier.  Prefer
    # the explicitly configured source column over the optional canonical
    # ``hospital`` column, which may be present but empty in newer exports.
    hospital_column = (
        data_config.get("hospital_column")
        or data_config.get("centro_column")
        or ("hospital" if "hospital" in df.columns else config.split.cohort_column)
    )
    hospital_filter = str(data_config.get("hospital_filter") or "all").strip()
    if hospital_filter.casefold() != "all":
        if hospital_column not in df.columns:
            raise ValueError(
                f"Cannot filter hospital '{hospital_filter}': column "
                f"'{hospital_column}' is missing from {data_path}."
            )
        # ``centro`` retains source labels (HURS, HURyC, HUVH, ...), while
        # the optional canonical ``hospital`` column uses rs/ryc/vh/....
        # Apply the alias map only to the canonical column.
        filter_value = hospital_filter.casefold()
        if hospital_column.casefold() != "centro":
            filter_value = {
                "hurs": "rs",
                "huryc": "ryc",
                "husc": "sc",
                "h set": "sc",
                "h u v h": "vh",
                "huvh": "vh",
                "huvr": "vr",
            }.get(filter_value, filter_value)
        hospital_mask = (
            df[hospital_column].astype("string").str.strip().str.casefold()
            == filter_value
        ).fillna(False)
        df = df.loc[hospital_mask].copy()
        if df.empty:
            raise ValueError(
                f"Hospital filter '{hospital_filter}' selected no rows from "
                f"column '{hospital_column}' in {data_path}."
            )
    rows_after_hospital_filter = len(df)
    original_rows = len(df)
    original_columns = list(df.columns)

    target_columns = _target_columns(config, job)
    if job.target.task_type == "conditional_binary":
        early_column, late_column = target_columns
        eligible = df[late_column].eq(1) & df[early_column].notna()
        dropped_missing_target_rows = int((~eligible).sum())
        df = df.loc[eligible].copy()
        y = df[early_column]
    else:
        target_column = target_columns[0]
        missing_targets = df[target_column].isna()
        dropped_missing_target_rows = int(missing_targets.sum())
        if dropped_missing_target_rows:
            df = df.loc[~missing_targets].copy()
        y = df[target_column]

    df, cohort_filter_report = _apply_cohort_row_filters(df, config)

    reserved_columns = set(_all_target_columns(config)) | {"episode_id", "record_id", "hospital", "centro"}
    reserved_columns.update(target_columns)
    weight_column = config.raw.get("data", {}).get("weight_column")
    sample_weight = None
    if weight_column and weight_column in df.columns:
        sample_weight = df[weight_column]
        reserved_columns.add(weight_column)

    candidate_columns = [column for column in df.columns if column not in reserved_columns]
    target_removed_columns = [column for column in original_columns if column in reserved_columns]
    resolution = resolve_feature_view(
        candidate_columns,
        job.feature_view,
        config.feature_groups,
    )
    feature_columns = list(resolution.selected_columns)
    X = _apply_policy_drops(df[feature_columns], job)
    feature_columns = list(X.columns)
    X, feature_na_report = _apply_feature_na_row_filter(X, config)
    y = y.loc[X.index]
    if sample_weight is not None:
        sample_weight = sample_weight.loc[X.index]
    if X.empty:
        raise ValueError(
            f"Feature view '{job.feature_view.name}' produced no columns for job "
            f"'{job.slug}'."
        )

    cohort_values = df.loc[X.index, hospital_column].copy() if hospital_column in df.columns else None
    group_column = config.split.group_column
    patient_groups = None
    if group_column:
        if group_column not in df.columns:
            raise ValueError(f"Configured split group column {group_column!r} is missing from {data_path}")
        group_values = df.loc[X.index, group_column]
        if group_values.isna().any():
            raise ValueError(f"Missing identifiers in split group column {group_column!r}")
        patient_groups = pd.Series(
            pd.factorize(group_values.astype("string"))[0],
            index=X.index,
            name=group_column,
        )
    return {
        "X": X,
        "episode_identifiers": df[["episode_id"]] if "episode_id" in df else pd.DataFrame(index=df.index),
        "y": y,
        "cohort_values": cohort_values,
        "patient_groups": patient_groups,
        "group_column": group_column if patient_groups is not None else None,
        "sample_weight": sample_weight,
        "classes": sorted(pd.Series(y).dropna().unique().tolist(), key=str),
        "feature_columns": feature_columns,
        "feature_view_resolution": resolution,
        "dropped_missing_target_rows": dropped_missing_target_rows,
        "original_rows": original_rows,
        "input_rows_before_hospital_filter": rows_before_hospital_filter,
        "rows_after_hospital_filter": rows_after_hospital_filter,
        "hospital_filter": hospital_filter,
        "hospital_column": hospital_column,
        "original_features": len(original_columns),
        "original_columns": original_columns,
        "rows_after_target_na_drop": original_rows - dropped_missing_target_rows,
        "rows_after_cohort_filters": cohort_filter_report["rows_after"],
        "rows_after_feature_na_filter": feature_na_report["rows_after"],
        "cohort_filter_report": cohort_filter_report,
        "feature_na_filter_report": feature_na_report,
        "target_removed_columns": target_removed_columns,
        "candidate_features_after_target_removal": len(candidate_columns),
    }


def _apply_cohort_row_filters(
    df: pd.DataFrame,
    config: BenchmarkConfig,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    rules = config.row_filters.cohort_rules
    report = {
        "status": "not_configured" if not rules else "disabled",
        "rows_before": len(df),
        "rows_after": len(df),
        "rows_dropped": 0,
        "rules": [],
    }
    if not rules:
        return df, report

    filtered = df
    applied = False
    enabled = False
    for rule in rules:
        rule_report = {
            "name": rule.name,
            "type": rule.type,
            "column": rule.column,
            "enabled": rule.enabled,
            "status": "disabled",
            "rows_before": len(filtered),
            "rows_after": len(filtered),
            "rows_dropped": 0,
            "values": rule.values,
            "min_count": rule.min_count,
            "min_fraction": rule.min_fraction,
            "drop_missing": rule.drop_missing,
        }
        if not rule.enabled:
            report["rules"].append(rule_report)
            continue
        enabled = True
        if rule.column not in filtered.columns:
            rule_report["status"] = "missing_column"
            report["rules"].append(rule_report)
            continue

        rule_input = filtered
        mask = _cohort_rule_mask(rule_input, rule)
        before = len(filtered)
        filtered = filtered.loc[mask].copy()
        rule_report.update(
            {
                "status": "applied",
                "rows_after": len(filtered),
                "rows_dropped": before - len(filtered),
            }
        )
        if rule.type == "min_frequency":
            counts = rule_input[rule.column].value_counts(dropna=False)
            kept_values = filtered[rule.column].dropna().unique().tolist()
            rule_report["kept_values"] = sorted(kept_values, key=str)
            rule_report["value_counts_before"] = {
                str(key): int(value) for key, value in counts.items()
            }
        applied = True
        report["rules"].append(rule_report)

    report.update(
        {
            "status": (
                "applied"
                if applied
                else ("configured_no_effect" if enabled else "disabled")
            ),
            "rows_after": len(filtered),
            "rows_dropped": len(df) - len(filtered),
        }
    )
    return filtered, report


def _cohort_rule_mask(df: pd.DataFrame, rule: Any) -> pd.Series:
    series = df[rule.column]
    if rule.type == "exclude_values":
        return ~series.isin(rule.values)
    if rule.type == "include_values":
        return series.isin(rule.values)
    if rule.type == "drop_missing":
        return series.notna()
    if rule.type == "min_frequency":
        counts = series.value_counts(dropna=False)
        total = len(series)
        keep_values = set(counts.index)
        if rule.min_count is not None:
            keep_values &= set(counts[counts >= rule.min_count].index)
        if rule.min_fraction is not None:
            keep_values &= set(counts[(counts / total) >= rule.min_fraction].index)
        mask = series.isin(keep_values)
        if not rule.drop_missing:
            mask = mask | series.isna()
        return mask
    raise ValueError(
        f"Unknown cohort row filter type '{rule.type}' for rule '{rule.name}'."
    )


def _apply_feature_na_row_filter(
    X: pd.DataFrame,
    config: BenchmarkConfig,
) -> tuple[pd.DataFrame, Dict[str, Any]]:
    spec = config.row_filters.feature_na
    report = {
        "status": "not_configured" if spec is None else "disabled",
        "rows_before": len(X),
        "rows_after": len(X),
        "rows_dropped": 0,
        "columns": [],
        "missing_columns": [],
        "mode": None if spec is None else spec.mode,
        "max_missing_fraction": None if spec is None else spec.max_missing_fraction,
    }
    if spec is None or not spec.enabled:
        return X, report

    columns, missing_columns = _resolve_feature_na_columns(X, spec)
    report["columns"] = columns
    report["missing_columns"] = missing_columns
    if not columns:
        report["status"] = "no_matching_columns"
        return X, report

    missing = X[columns].isna()
    if spec.mode == "any":
        drop_mask = missing.any(axis=1)
    elif spec.mode == "all":
        drop_mask = missing.all(axis=1)
    elif spec.mode == "max_fraction":
        if spec.max_missing_fraction is None:
            raise ValueError(
                "feature_na_filter.mode=max_fraction requires max_missing_fraction."
            )
        drop_mask = missing.mean(axis=1) > spec.max_missing_fraction
    else:
        raise ValueError(f"Unknown feature_na_filter mode '{spec.mode}'.")

    filtered = X.loc[~drop_mask].copy()
    report.update(
        {
            "status": "applied",
            "rows_after": len(filtered),
            "rows_dropped": int(drop_mask.sum()),
        }
    )
    return filtered, report


def _resolve_feature_na_columns(X: pd.DataFrame, spec: Any) -> tuple[list[str], list[str]]:
    selected = set()
    missing = []
    for column in spec.columns:
        if column in X.columns:
            selected.add(column)
        else:
            missing.append(column)
    patterns = spec.include_patterns or (["*"] if not spec.columns else [])
    for pattern in patterns:
        selected.update(column for column in X.columns if fnmatch(column, pattern))
    for column in spec.exclude_columns:
        selected.discard(column)
    for pattern in spec.exclude_patterns:
        selected = {column for column in selected if not fnmatch(column, pattern)}
    return sorted(selected), missing


def _target_columns(config: BenchmarkConfig, job: BenchmarkJob) -> list[str]:
    columns = list(job.target.columns) if job.target.columns else [job.target.name]
    missing = [column for column in columns if column not in _data_columns(config)]
    if missing:
        raise ValueError(
            f"Target '{job.target.name}' references missing columns: {missing}"
        )
    if job.target.task_type == "conditional_binary":
        if len(columns) != 2:
            raise ValueError("conditional_binary targets require [early, late] columns.")
        return columns
    if len(columns) != 1:
        raise NotImplementedError(
            "This benchmark runner currently supports one target column per job."
        )
    return columns


def _all_target_columns(config: BenchmarkConfig) -> list[str]:
    columns: list[str] = []
    for target in config.targets:
        columns.extend(target.columns or [target.name])
    columns.extend(config.raw.get("data", {}).get("target_like_columns", []))
    return columns


def _data_columns(config: BenchmarkConfig) -> list[str]:
    data = config.raw.get("data", {})
    data_path = Path(data.get("input_csv") or data.get("path") or "")
    if str(data_path) in {"", "."}:
        raise ValueError("Benchmark config must define data.input_csv.")
    if not data_path.is_absolute():
        candidate = config.path.parent / data_path
        data_path = candidate if candidate.exists() else data_path
    return pd.read_csv(data_path, nrows=0).columns.tolist()


def _apply_policy_drops(X: pd.DataFrame, job: BenchmarkJob) -> pd.DataFrame:
    drop_columns = set(job.feature_policy.drop_columns)
    for pattern in job.feature_policy.drop_patterns:
        drop_columns.update(column for column in X.columns if fnmatch(column, pattern))
    kept = [column for column in X.columns if column not in drop_columns]
    return X[kept]


def _cross_validate_job(
    *,
    config: BenchmarkConfig,
    job: BenchmarkJob,
    pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    sample_weight: pd.Series | None,
    strategy: str = "stratified_pooled",
    groups: pd.Series | None = None,
    patient_groups: pd.Series | None = None,
    cohort_values: pd.Series | None = None,
    synthetic_output_dir: Path | None = None,
    episode_identifiers: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if strategy == "leave_one_cohort_out":
        if groups is None:
            raise ValueError("Leave-one-cohort-out evaluation requires cohort values.")
        unique_groups = sorted(pd.Series(groups).dropna().unique().tolist(), key=str)
        if len(unique_groups) < 2:
            raise ValueError("Leave-one-cohort-out evaluation requires at least two cohorts.")
        splits = []
        group_array = np.asarray(groups)
        for held_out in unique_groups:
            validation_idx = np.flatnonzero(group_array == held_out)
            train_idx = np.flatnonzero(group_array != held_out)
            if patient_groups is not None:
                held_out_patients = set(patient_groups.iloc[validation_idx].tolist())
                train_idx = np.asarray([
                    idx for idx in train_idx
                    if patient_groups.iloc[idx] not in held_out_patients
                ], dtype=int)
            if not len(train_idx) or not len(validation_idx):
                continue
            splits.append((train_idx, validation_idx, str(held_out)))
    else:
        splitter = _build_splitter(
            config, y, task_type=_model_task_type(job), cohort_values=cohort_values,
            groups=patient_groups,
        )
        strata = _joint_strata(y, cohort_values, _model_task_type(job))
        split_iter = (
            splitter.split(X, strata, patient_groups)
            if patient_groups is not None else splitter.split(X, strata)
        )
        splits = [(a, b, None) for a, b in split_iter]
    fold_rows = []
    prediction_frames = []

    for fold, (train_idx, validation_idx, held_out_cohort) in enumerate(splits):
        estimator = clone(pipeline)
        fit_params = {}
        if sample_weight is not None:
            fit_params["model__sample_weight"] = sample_weight.iloc[train_idx]
        # sklearn Pipeline.fit calls fit/fit_transform on every preprocessing
        # step using only the fold-training rows, then fits the final model.
        estimator.fit(X.iloc[train_idx], y.iloc[train_idx], **fit_params)
        if synthetic_output_dir is not None:
            _save_synthetic_episodes(
                estimator, synthetic_output_dir / f"fold_{fold:02d}.csv",
                episode_identifiers=episode_identifiers,
                fit_context=strategy, fold=fold,
            )

        y_true = y.iloc[validation_idx].reset_index(drop=True)
        # Pipeline.predict calls transform on the fitted preprocessing steps for
        # the validation rows. No imputer/qcut/scaler/category mapping is refit.
        y_pred = pd.Series(
            np.asarray(estimator.predict(X.iloc[validation_idx])).ravel()
        ).reset_index(drop=True)
        proba = (
            _predict_proba(estimator, X.iloc[validation_idx])
            if _model_task_type(job) != "continuous"
            else None
        )
        classes = _estimator_classes(estimator)
        fold_metrics = _aggregate_metrics(
            y_true=y_true,
            y_pred=y_pred,
            proba=proba,
            classes=classes,
            task_type=_model_task_type(job),
            positive_label=job.target.positive_label,
        )
        fold_metrics.update(
            {
                "fold": fold,
                "train_rows": int(len(train_idx)),
                "validation_rows": int(len(validation_idx)),
                "evaluation": strategy,
                "held_out_cohort": held_out_cohort,
            }
        )
        fold_rows.append(fold_metrics)

        pred_frame = pd.DataFrame(
            {
                "fold": fold,
                "row_index": X.index[validation_idx],
                "y_true": y_true,
                "y_pred": y_pred,
                "evaluation": strategy,
                "held_out_cohort": held_out_cohort,
            }
        )
        if proba is not None:
            all_classes = sorted(pd.Series(y).dropna().unique().tolist(), key=str)
            probability_columns = {
                f"proba_{class_value}": np.zeros(len(pred_frame), dtype=float)
                for class_value in all_classes
            }
            for class_idx, class_value in enumerate(classes):
                probability_columns[f"proba_{class_value}"] = proba[:, class_idx]
            pred_frame = pd.concat(
                [pred_frame, pd.DataFrame(probability_columns, index=pred_frame.index)],
                axis=1,
            )
        prediction_frames.append(pred_frame)

    return pd.DataFrame(fold_rows), pd.concat(prediction_frames, ignore_index=True)


def _evaluation_comparison(
    metric: str | None,
    pooled_metrics: Dict[str, Any],
    leave_one_cohort_metrics: Dict[str, Any],
) -> Dict[str, Any]:
    if not metric or metric not in pooled_metrics or metric not in leave_one_cohort_metrics:
        return {"metric": metric, "pooled": None, "leave_one_cohort_out": None, "difference": None}
    pooled = pooled_metrics[metric]
    leave_one_cohort = leave_one_cohort_metrics[metric]
    return {
        "metric": metric,
        "pooled": pooled,
        "leave_one_cohort_out": leave_one_cohort,
        "difference": (
            leave_one_cohort - pooled
            if pooled is not None and leave_one_cohort is not None
            else None
        ),
    }


def _save_synthetic_episodes(estimator, path, *, episode_identifiers, fit_context, fold):
    """Write generated examples with exact source rows and interpolation steps."""
    sampler = getattr(estimator, "named_steps", {}).get("smotenc")
    if sampler is None:
        return None
    frame = sampler.synthetic_episodes_.copy()
    context = f"{fit_context}_fold_{fold}" if fold is not None else fit_context
    frame["synthetic_episode_id"] = context + "__" + frame["synthetic_episode_id"].astype(str)
    frame.insert(0, "fit_context", fit_context)
    frame.insert(1, "fold", fold)
    if episode_identifiers is not None and "episode_id" in episode_identifiers:
        for suffix in ("a", "b"):
            source_column = f"source_row_index_{suffix}"
            id_column = f"source_episode_id_{suffix}"
            identifiers = episode_identifiers["episode_id"]
            frame[id_column] = frame[source_column].map(identifiers)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return path


def _fit_and_evaluate_test(
    *,
    job: BenchmarkJob,
    pipeline,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    sample_weight_train: pd.Series | None,
    synthetic_output_path: Path | None = None,
    episode_identifiers: pd.DataFrame | None = None,
) -> tuple[Dict[str, Any], pd.DataFrame, Any]:
    estimator = clone(pipeline)
    fit_params = {}
    if sample_weight_train is not None:
        fit_params["model__sample_weight"] = sample_weight_train
    # Fit the whole pipeline once on the full training subset. The held-out test
    # set is not seen while preprocessing statistics or model parameters are fit.
    estimator.fit(X_train, y_train, **fit_params)
    if synthetic_output_path is not None:
        _save_synthetic_episodes(
            estimator, synthetic_output_path,
            episode_identifiers=episode_identifiers,
            fit_context="test_train_partition", fold=None,
        )

    # This prediction path applies Pipeline.transform to X_test before the model
    # predicts, reusing preprocessing learned from X_train.
    y_pred = pd.Series(np.asarray(estimator.predict(X_test)).ravel(), index=X_test.index)
    proba = (
        _predict_proba(estimator, X_test)
        if _model_task_type(job) != "continuous"
        else None
    )
    classes = _estimator_classes(estimator)
    metrics = _aggregate_metrics(
        y_true=y_test,
        y_pred=y_pred,
        proba=proba,
        classes=classes,
        task_type=_model_task_type(job),
        positive_label=job.target.positive_label,
    )
    predictions = pd.DataFrame(
        {
            "row_index": X_test.index,
            "y_true": y_test.to_numpy(),
            "y_pred": y_pred.to_numpy(),
        }
    )
    if proba is not None:
        probability_columns = {
            f"proba_{class_value}": proba[:, class_idx]
            for class_idx, class_value in enumerate(classes)
        }
        predictions = pd.concat(
            [predictions, pd.DataFrame(probability_columns, index=predictions.index)],
            axis=1,
        )
    return metrics, predictions, estimator


def _build_and_write_audit(
    *,
    output_dir: Path,
    prepared: Dict[str, Any],
    split_data: Dict[str, Any],
    final_estimator,
    build_result: PipelineBuildResult,
    job: BenchmarkJob,
) -> Dict[str, Any]:
    preprocess = final_estimator.named_steps["preprocess"]
    encoder = final_estimator.named_steps.get("autoencoder")
    constant_filter = final_estimator.named_steps["constant_features"]
    correlation_filter = final_estimator.named_steps["correlation_filter"]
    feature_selection = final_estimator.named_steps["feature_selection"]

    preprocessing_audit = save_preprocessing_audit(
        final_estimator,
        split_data["X_train"],
        output_dir / "preprocessing_audit",
        groups=split_data.get("groups_train"),
        row_identifiers=prepared["episode_identifiers"].loc[split_data["X_train"].index],
        transform_frames={"test": split_data["X_test"]},
        transform_identifiers={
            "test": prepared["episode_identifiers"].loc[split_data["X_test"].index]
        },
    )

    transformed_train = preprocess.transform(split_data["X_train"])
    transformed_train = _as_dataframe(
        transformed_train, preprocess.get_feature_names_out()
    )
    if encoder is not None:
        transformed_train = _as_dataframe(
            encoder.transform(transformed_train), encoder.get_feature_names_out()
        )
    transformed_train = _as_dataframe(
        constant_filter.transform(transformed_train),
        constant_filter.get_feature_names_out(),
    )
    # Ask the fitted transformers for their names one step at a time. An
    # imbalanced-learn pipeline may have samplers before ``preprocess``;
    # samplers such as SMOTENC do not implement get_feature_names_out(), so
    # asking the sliced pipeline for names fails even though fitting worked.
    transformed_feature_names = (
        encoder.get_feature_names_out().tolist()
        if encoder is not None
        else preprocess.get_feature_names_out().tolist()
    )
    transformed_feature_names = constant_filter.get_feature_names_out(
        transformed_feature_names
    ).tolist()
    correlated_feature_names = correlation_filter.get_feature_names_out(
        transformed_feature_names
    ).tolist()
    selected_feature_names = feature_selection.get_feature_names_out(
        correlated_feature_names
    ).tolist()
    final_features = _ranked_final_features(
        selected_feature_names,
        feature_selection,
    )

    shap_selected_features = _shap_rfecv_selected_features(feature_selection)
    feature_filtering_audit = _feature_filtering_audit(
        prepared=prepared,
        final_features=final_features,
        shap_selected_features=shap_selected_features,
        feature_selection=feature_selection,
        job=job,
    )

    final_features_path = output_dir / "final_features.csv"
    _final_features_report(final_features, feature_filtering_audit).to_csv(
        final_features_path,
        index=False,
    )

    feature_filtering_audit_path = output_dir / "feature_filtering_audit.csv"
    feature_filtering_audit.to_csv(feature_filtering_audit_path, index=False)

    shap_selected_features_path = output_dir / "shap_rfecv_selected_features.csv"
    shap_selected_features.to_csv(shap_selected_features_path, index=False)

    imputation_report = _imputation_report(preprocess)
    imputation_report_path = output_dir / "imputation_report.csv"
    imputation_report.to_csv(imputation_report_path, index=False)

    corr_numeric = transformed_train.select_dtypes(include=[np.number])
    corr_matrix = corr_numeric.corr(method="spearman").fillna(0.0)
    corr_matrix_path = output_dir / "correlation_matrix.csv"
    corr_matrix.to_csv(corr_matrix_path)

    corr_pairs = _top_correlation_pairs(
        corr_matrix,
        threshold=job.feature_policy.correlation_filter.threshold,
        variances=corr_numeric.var(),
        dropped_features=set(correlation_filter.dropped_features_),
    )
    corr_pairs_path = output_dir / "correlation_pairs.csv"
    corr_pairs.to_csv(corr_pairs_path, index=False)
    shap_history = _shap_rfecv_history(feature_selection)
    shap_history_path = output_dir / "shap_rfecv_history.csv"
    shap_history.to_csv(shap_history_path, index=False)

    numeric_builder = preprocess.numeric_pipeline_
    qcut_created = [
        f"{column}_qcut"
        for column, bins in numeric_builder.qcut_bins_.items()
        if len(bins) >= 2
    ]
    iqr_report = _iqr_report(split_data["X_train"], numeric_builder)
    feature_view = prepared["feature_view_resolution"]
    policy_dropped = sorted(
        set(feature_view.selected_columns) - set(prepared["feature_columns"])
    )
    feature_set_status = getattr(feature_selection, "status_", "unknown")

    summary = {
        "rows": {
            "input_rows_before_hospital_filter": prepared[
                "input_rows_before_hospital_filter"
            ],
            "hospital_filter": prepared["hospital_filter"],
            "rows_after_hospital_filter": prepared["rows_after_hospital_filter"],
            "original_rows": prepared["original_rows"],
            "rows_dropped_missing_target": prepared["dropped_missing_target_rows"],
            "rows_after_target_na_drop": prepared["rows_after_target_na_drop"],
            "rows_after_cohort_filters": prepared["rows_after_cohort_filters"],
            "rows_dropped_custom_filters": prepared["cohort_filter_report"][
                "rows_dropped"
            ],
            "custom_filters_status": prepared["cohort_filter_report"]["status"],
            "custom_filters": prepared["cohort_filter_report"]["rules"],
            "rows_after_feature_na_filter": prepared["rows_after_feature_na_filter"],
            "rows_dropped_feature_na": prepared["feature_na_filter_report"][
                "rows_dropped"
            ],
            "feature_na_row_filter_status": prepared["feature_na_filter_report"][
                "status"
            ],
            "feature_na_row_filter": prepared["feature_na_filter_report"],
            "train_rows": len(split_data["X_train"]),
            "validation_folds": job_feature_cv_summary(job, split_data),
            "test_rows": len(split_data["X_test"]),
        },
        "features": {
            "original_features": prepared["original_features"],
            "target_removed_features": {
                "count": len(prepared["target_removed_columns"]),
                "columns": prepared["target_removed_columns"],
            },
            "candidate_features_after_target_removal": prepared[
                "candidate_features_after_target_removal"
            ],
            "feature_view": {
                "name": feature_view.feature_view,
                "selected_count": len(feature_view.selected_columns),
                "excluded_count": len(feature_view.excluded_columns),
                "excluded_columns": feature_view.excluded_columns,
                "included_by_group": feature_view.included_by_group,
                "excluded_by_group": feature_view.excluded_by_group,
            },
            "feature_policy_dropped": {
                "count": len(policy_dropped),
                "columns": policy_dropped,
                "drop_columns": job.feature_policy.drop_columns,
                "drop_patterns": job.feature_policy.drop_patterns,
            },
            "selected_input_features": len(prepared["feature_columns"]),
            "features_dropped_too_many_na": {
                "count": len(preprocess.dropped_missing_features_),
                "columns": preprocess.dropped_missing_features_,
                "status": "train_fitted" if preprocess.max_feature_missing_fraction is not None else "not_configured",
                "max_missing_fraction": preprocess.max_feature_missing_fraction,
            },
            "recoded_variables_created": {
                "count": len(qcut_created),
                "columns": qcut_created,
                "source": "qcut_numeric",
            },
            "imputation": {
                "missing_data_strategy": job.missing_data_strategy,
                "missingness_threshold": job.missingness_threshold,
                "missingness_indicators": job.missingness_indicators,
                "numeric_strategy": job.feature_policy.impute_numeric,
                "categorical_strategy": job.feature_policy.impute_categorical,
                "imputed_feature_count": int(len(imputation_report)),
                "details_file": "imputation_report.csv",
            },
            "preprocessing_trace": preprocessing_audit,
            "iqr_outlier_handling": {
                "strategy": job.feature_policy.iqr_outlier_handling,
                "multiplier": job.feature_policy.iqr_multiplier,
                "features_with_bounds": len(numeric_builder.iqr_bounds_),
                "outliers_replaced_with_na_total": int(
                    iqr_report["outliers_replaced_with_na"].sum()
                ),
                "top_features": iqr_report.head(20).to_dict(orient="records"),
            },
            "qcut_numeric": {
                "strategy": job.feature_policy.qcut_numeric,
                "requested_bins": job.feature_policy.qcut_bins,
                "created_count": len(qcut_created),
                "created_columns": qcut_created,
            },
            "categorical_encoding": _categorical_encoding_summary(preprocess),
            "autoencoder": {
                "architecture": job.encoder_architecture,
                "strategy": job.representation_strategy,
                "latent_dimension": job.latent_dimension,
                "corruption_rate": job.corruption_rate,
                "mortality_loss_weight": job.mortality_loss_weight,
                "missingness_mask": job.missingness_mask,
                "enabled": encoder is not None,
                "input_features": len(getattr(encoder, "feature_names_in_", [])) if encoder is not None else None,
                "output_features": len(getattr(encoder, "feature_names_out_", [])) if encoder is not None else None,
                "iterations": getattr(encoder, "n_iter_", None) if encoder is not None else None,
                "training_loss": getattr(encoder, "training_loss_", None) if encoder is not None else None,
            },
            "calibration": {
                "enabled": job.feature_policy.calibration.enabled,
                "method": job.feature_policy.calibration.method,
                "cv": job.feature_policy.calibration.cv,
                "ensemble": job.feature_policy.calibration.ensemble,
            },
            "correlation": {
                "enabled": job.feature_policy.correlation_filter.enabled,
                "mode": job.feature_policy.correlation_filter.mode,
                "threshold": job.feature_policy.correlation_filter.threshold,
                "matrix_file": "correlation_matrix.csv",
                "pairs_file": "correlation_pairs.csv",
                "pairs_above_threshold": int(len(corr_pairs)),
                "dropped_count": len(correlation_filter.dropped_features_),
                "dropped_features": correlation_filter.dropped_features_,
            },
            "constant_features": {
                "dropped_count": len(constant_filter.constant_features_),
                "dropped_features": constant_filter.constant_features_,
                "file": "preprocessing_audit/constant_features.csv",
            },
            "feature_selection": {
                "strategy": job.feature_set.strategy,
                "max_features": job.feature_set.max_features,
                "status": feature_set_status,
                "cache_status": getattr(
                    feature_selection, "cache_status_", "not_applicable"
                ),
                "cache_file": getattr(feature_selection, "cache_path_", None),
                "ranking_feature_count": len(
                    getattr(feature_selection, "ranking_features_", [])
                ),
                "best_score": getattr(feature_selection, "best_score_", None),
                "selector_rows": getattr(feature_selection, "selector_rows_", None),
                "selector_cv_splits": getattr(feature_selection, "cv_splits", None),
                "selector_step_fraction": getattr(
                    feature_selection,
                    "step_fraction",
                    None,
                ),
                "selector_min_features_to_select": getattr(
                    feature_selection,
                    "min_features_to_select",
                    None,
                ),
                "selector_max_shap_rows": getattr(
                    feature_selection,
                    "max_shap_rows",
                    None,
                ),
                "selector_max_rows": getattr(
                    feature_selection,
                    "max_selector_rows",
                    None,
                ),
                "selector_estimator_params": getattr(
                    feature_selection,
                    "selector_estimator_params_",
                    {},
                ),
                "history_file": "shap_rfecv_history.csv",
                "history_rounds": int(len(shap_history)),
                "selected_features_file": "shap_rfecv_selected_features.csv",
                "selected_feature_count": int(
                    shap_selected_features["selected"].sum()
                ),
                "kept_count": len(final_features),
                "dropped_count": len(
                    getattr(feature_selection, "dropped_features_", [])
                ),
                "dropped_features": getattr(
                    feature_selection, "dropped_features_", []
                ),
                "kept_features_file": "final_features.csv",
                "filtering_audit_file": "feature_filtering_audit.csv",
            },
        },
        "files": {
            "final_features": "final_features.csv",
            "feature_filtering_audit": "feature_filtering_audit.csv",
            "imputation_report": "imputation_report.csv",
            "correlation_matrix": "correlation_matrix.csv",
            "correlation_pairs": "correlation_pairs.csv",
            "constant_features": "preprocessing_audit/constant_features.csv",
            "shap_rfecv_history": "shap_rfecv_history.csv",
            "shap_rfecv_selected_features": "shap_rfecv_selected_features.csv",
            "preprocessing_audit": "preprocessing_audit/audit.json",
            "hospital_split_balance": "hospital_split_balance.csv",
        },
    }
    return {
        "summary": summary,
        "files": list(summary["files"].values()),
    }


def _write_hospital_split_balance(path, prepared, split_data, cv_predictions, job):
    """Write realized site and event counts for holdout and each validation fold."""
    y = prepared["y"]
    hospitals = prepared.get("cohort_values")
    groups = prepared.get("patient_groups")
    is_binary = _model_task_type(job) == "binary"
    positive_label = job.target.positive_label if job.target.positive_label is not None else 1
    partitions = [
        ("holdout", "train", split_data["X_train"].index),
        ("holdout", "test", split_data["X_test"].index),
    ]
    for fold in sorted(cv_predictions["fold"].unique().tolist()):
        indices = cv_predictions.loc[cv_predictions["fold"].eq(fold), "row_index"].tolist()
        partitions.append((f"validation_fold_{fold}", "validation", indices))
    rows = []
    for fold_name, partition, indices in partitions:
        indices = pd.Index(indices)
        target = y.loc[indices]
        site_values = (
            pd.Series("all", index=indices)
            if hospitals is None else hospitals.loc[indices].astype("string").fillna("<missing>")
        )
        group_values = None if groups is None else groups.loc[indices]
        for hospital in sorted(site_values.unique().tolist(), key=str):
            selected_indices = site_values.index[site_values.eq(hospital).to_numpy()]
            site_y = target.loc[selected_indices]
            site_groups = None if group_values is None else group_values.loc[site_y.index]
            rows.append({
                "fold": fold_name,
                "partition": partition,
                "hospital": str(hospital),
                "rows": int(len(site_y)),
                "patient_groups": None if site_groups is None else int(site_groups.nunique()),
                "positive_cases": int(site_y.eq(positive_label).sum()) if is_binary else None,
                "prevalence": float(site_y.eq(positive_label).mean()) if is_binary and len(site_y) else None,
                "mean_target": float(pd.to_numeric(site_y, errors="coerce").mean()) if not is_binary else None,
            })
    pd.DataFrame(rows).to_csv(path, index=False)


def job_feature_cv_summary(job: BenchmarkJob, split_data: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "strategy": job.feature_set.strategy,
        "cv_source": "training_subset_only",
        "training_subset_rows": len(split_data["X_train"]),
    }


def _as_dataframe(X, columns) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(np.asarray(X), columns=list(columns))


def _imputation_report(preprocess) -> pd.DataFrame:
    rows = []
    numeric_builder = preprocess.numeric_pipeline_
    if numeric_builder.imputer_ is not None:
        statistics = getattr(numeric_builder.imputer_, "statistics_", None)
        for column, value in zip(
            numeric_builder.feature_names_out_,
            statistics if statistics is not None else [None] * len(numeric_builder.feature_names_out_),
        ):
            rows.append(
                {
                    "feature": column,
                    "source": "numeric",
                    "strategy": numeric_builder.impute_numeric,
                    "fill_value": value,
                }
            )
    if preprocess.categorical_imputer_ is not None:
        for column, value in zip(
            list(preprocess.categorical_columns_),
            preprocess.categorical_imputer_.statistics_,
        ):
            rows.append(
                {
                    "feature": column,
                    "source": "categorical",
                    "strategy": preprocess.impute_categorical,
                    "fill_value": value,
                }
            )
    return pd.DataFrame(rows, columns=["feature", "source", "strategy", "fill_value"])


def _iqr_report(X_train: pd.DataFrame, numeric_builder) -> pd.DataFrame:
    rows = []
    numeric = X_train[list(numeric_builder.feature_names_in_)].apply(
        pd.to_numeric, errors="coerce"
    )
    for column, (lower, upper) in numeric_builder.iqr_bounds_.items():
        mask = (numeric[column] < lower) | (numeric[column] > upper)
        rows.append(
            {
                "feature": column,
                "lower_bound": lower,
                "upper_bound": upper,
                "outliers_replaced_with_na": int(mask.sum()),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "feature",
            "lower_bound",
            "upper_bound",
            "outliers_replaced_with_na",
        ],
    ).sort_values(
        "outliers_replaced_with_na", ascending=False
    )


def _top_correlation_pairs(
    corr: pd.DataFrame,
    threshold: float,
    variances: pd.Series,
    dropped_features: set[str],
) -> pd.DataFrame:
    rows = []
    columns = list(corr.columns)
    for left_idx, left in enumerate(columns):
        for right in columns[left_idx + 1 :]:
            value = float(abs(corr.loc[left, right]))
            if value > threshold:
                left_variance = float(variances.get(left, np.nan))
                right_variance = float(variances.get(right, np.nan))
                higher_variance_feature = (
                    left if left_variance >= right_variance else right
                )
                rows.append(
                    {
                        "feature_1": left,
                        "feature_2": right,
                        "abs_spearman": value,
                        "feature_1_variance": left_variance,
                        "feature_2_variance": right_variance,
                        "higher_variance_feature": higher_variance_feature,
                        "feature_1_status": (
                            "dropped" if left in dropped_features else "kept"
                        ),
                        "feature_2_status": (
                            "dropped" if right in dropped_features else "kept"
                        ),
                    }
                )
    return pd.DataFrame(
        rows,
        columns=[
            "feature_1",
            "feature_2",
            "abs_spearman",
            "feature_1_variance",
            "feature_2_variance",
            "higher_variance_feature",
            "feature_1_status",
            "feature_2_status",
        ],
    ).sort_values("abs_spearman", ascending=False)


def _categorical_encoding_summary(preprocess) -> Dict[str, Any]:
    # The fitted preprocessor may drop columns whose missingness exceeds the
    # configured threshold. Report and encode only the columns the encoder saw.
    columns = list(
        getattr(preprocess, "categorical_columns_", preprocess.categorical_columns)
    )
    if preprocess.one_hot_encoder_ is None:
        return {
            "handling": preprocess.categorical_handling,
            "input_columns": columns,
            "created_columns_count": 0,
            "created_columns": [],
        }
    created = preprocess.one_hot_encoder_.get_feature_names_out(columns).tolist()
    return {
        "handling": preprocess.categorical_handling,
        "input_columns": columns,
        "created_columns_count": len(created),
        "created_columns": created,
    }


def _ranked_final_features(final_features: list[str], feature_selection) -> list[str]:
    selected_features = list(getattr(feature_selection, "selected_features_", []))
    if (
        getattr(feature_selection, "strategy", None) == "shap_rfecv"
        and selected_features
    ):
        return selected_features
    return final_features


def _final_features_report(
    final_features: list[str],
    feature_filtering_audit: pd.DataFrame,
) -> pd.DataFrame:
    if (
        feature_filtering_audit.empty
        or "feature" not in feature_filtering_audit.columns
    ):
        return pd.DataFrame({"feature": final_features})

    audit_by_feature = feature_filtering_audit.set_index("feature", drop=False)
    rows = []
    for position, feature in enumerate(final_features, start=1):
        if feature not in audit_by_feature.index:
            rows.append(
                {
                    "position": position,
                    "feature": feature,
                    "feature_view_selected": None,
                    "feature_policy_kept": None,
                    "rfecv_selected": None,
                    "used_in_model": True,
                    "rfecv_rank": None,
                    "mean_abs_shap": None,
                    "score_available": False,
                }
            )
            continue

        item = audit_by_feature.loc[feature]
        rows.append(
            {
                "position": position,
                "feature": feature,
                "feature_view_selected": item.get("feature_view_selected"),
                "feature_policy_kept": item.get("feature_policy_kept"),
                "rfecv_selected": item.get("rfecv_selected"),
                "used_in_model": item.get("used_in_model"),
                "rfecv_rank": item.get("rfecv_rank"),
                "mean_abs_shap": item.get("mean_abs_shap"),
                "score_available": item.get("score_available"),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "position",
            "feature",
            "feature_view_selected",
            "feature_policy_kept",
            "rfecv_selected",
            "used_in_model",
            "rfecv_rank",
            "mean_abs_shap",
            "score_available",
        ],
    )


def _feature_filtering_audit(
    *,
    prepared: Dict[str, Any],
    final_features: list[str],
    shap_selected_features: pd.DataFrame,
    feature_selection,
    job: BenchmarkJob,
) -> pd.DataFrame:
    feature_view = prepared["feature_view_resolution"]
    feature_view_selected = list(feature_view.selected_columns)
    feature_policy_kept = list(prepared["feature_columns"])
    policy_dropped = sorted(set(feature_view_selected) - set(feature_policy_kept))
    rfecv_enabled = getattr(feature_selection, "strategy", None) == "shap_rfecv"
    final_feature_set = set(final_features)

    shap_by_feature = (
        shap_selected_features.set_index("feature", drop=False)
        if (
            not shap_selected_features.empty
            and "feature" in shap_selected_features.columns
        )
        else pd.DataFrame()
    )
    rows = []
    ordered_features = _ordered_unique([
        *feature_view_selected,
        *feature_policy_kept,
        *list(getattr(feature_selection, "ranking_features_", [])),
        *final_features,
    ])
    for feature in ordered_features:
        item = (
            shap_by_feature.loc[feature]
            if feature in shap_by_feature.index
            else None
        )
        feature_policy_kept_flag = feature in feature_policy_kept
        rfecv_selected = (
            bool(item.get("selected"))
            if item is not None and rfecv_enabled
            else feature_policy_kept_flag
        )
        used_in_model = feature in final_feature_set
        rows.append(
            {
                "feature": feature,
                "feature_view_selected": feature in feature_view_selected,
                "feature_view_excluded": feature in feature_view.excluded_columns,
                "feature_policy_kept": feature_policy_kept_flag,
                "feature_policy_dropped": feature in policy_dropped,
                "rfecv_enabled": rfecv_enabled,
                "rfecv_selected": rfecv_selected,
                "used_in_model": used_in_model,
                "drop_stage": _feature_drop_stage(
                    feature=feature,
                    feature_view_selected=feature in feature_view_selected,
                    feature_policy_kept=feature_policy_kept_flag,
                    rfecv_selected=rfecv_selected,
                    used_in_model=used_in_model,
                    rfecv_enabled=rfecv_enabled,
                ),
                "rfecv_rank": item.get("rank") if item is not None else None,
                "mean_abs_shap": (
                    item.get("mean_abs_shap") if item is not None else None
                ),
                "score_available": (
                    item.get("score_available") if item is not None else False
                ),
                "feature_view": feature_view.feature_view,
                "feature_policy": job.feature_policy.name,
                "feature_set": job.feature_set.name,
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "feature",
            "feature_view_selected",
            "feature_view_excluded",
            "feature_policy_kept",
            "feature_policy_dropped",
            "rfecv_enabled",
            "rfecv_selected",
            "used_in_model",
            "drop_stage",
            "rfecv_rank",
            "mean_abs_shap",
            "score_available",
            "feature_view",
            "feature_policy",
            "feature_set",
        ],
    )


def _ordered_unique(values: list[str]) -> list[str]:
    seen = set()
    ordered = []
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        ordered.append(value)
    return ordered


def _feature_drop_stage(
    *,
    feature: str,
    feature_view_selected: bool,
    feature_policy_kept: bool,
    rfecv_selected: bool,
    used_in_model: bool,
    rfecv_enabled: bool,
) -> str:
    if used_in_model:
        return "used_in_model"
    if not feature_view_selected:
        return "feature_view"
    if not feature_policy_kept:
        return "feature_policy"
    if rfecv_enabled and not rfecv_selected:
        return "rfecv"
    return "not_used"


def _shap_rfecv_selected_features(feature_selection) -> pd.DataFrame:
    ranking_features = list(getattr(feature_selection, "ranking_features_", []))
    ranking_importances = list(getattr(feature_selection, "ranking_importances_", []))
    scores_by_feature = {
        item.get("feature"): item.get("mean_abs_shap")
        for item in ranking_importances
        if isinstance(item, dict) and item.get("feature") is not None
    }
    selected_feature_list = list(getattr(feature_selection, "selected_features_", []))
    selected_features = set(selected_feature_list)
    dropped_features = set(getattr(feature_selection, "dropped_features_", []))
    rows = []
    for rank, feature in enumerate(ranking_features, start=1):
        score = scores_by_feature.get(feature)
        rows.append(
            {
                "rank": rank,
                "feature": feature,
                "mean_abs_shap": score,
                "score_available": score is not None,
                "selected": feature in selected_features,
                "dropped": feature in dropped_features,
            }
        )

    if not rows:
        for rank, feature in enumerate(selected_feature_list, start=1):
            rows.append(
                {
                    "rank": rank,
                    "feature": feature,
                    "mean_abs_shap": None,
                    "score_available": False,
                    "selected": True,
                    "dropped": False,
                }
            )

    return pd.DataFrame(
        rows,
        columns=[
            "rank",
            "feature",
            "mean_abs_shap",
            "score_available",
            "selected",
            "dropped",
        ],
    )


def _shap_rfecv_history(feature_selection) -> pd.DataFrame:
    rows = []
    for item in getattr(feature_selection, "history_", []):
        rows.append(
            {
                "round": item.get("round"),
                "n_features": item.get("n_features"),
                "cv_score": item.get("cv_score"),
                "best_score_so_far": item.get("best_score_so_far"),
                "metric_delta": item.get("metric_delta"),
                "removed_features": "|".join(item.get("removed_features") or []),
                "status": getattr(feature_selection, "status_", "unknown"),
            }
        )
    if not rows:
        # A blank CSV is ambiguous: it used to look like RFECV had failed even
        # when the feature set was intentionally configured as ``none``. Keep
        # the audit artifact non-empty and explicit about why no curve exists.
        rows.append(
            {
                "round": 0,
                "n_features": len(getattr(feature_selection, "selected_features_", [])),
                "cv_score": None,
                "best_score_so_far": None,
                "metric_delta": None,
                "removed_features": "",
                "status": getattr(feature_selection, "status_", "not_configured"),
            }
        )
    return pd.DataFrame(
        rows,
        columns=[
            "round",
            "n_features",
            "cv_score",
            "best_score_so_far",
            "metric_delta",
            "removed_features",
            "status",
        ],
    )


def _build_splitter(
    config: BenchmarkConfig,
    y: pd.Series,
    cv_splits: int | None = None,
    task_type: str = "binary",
    cohort_values: pd.Series | None = None,
    groups: pd.Series | None = None,
):
    if config.split.strategy != "cross_validation":
        raise NotImplementedError(
            "Only split.strategy='cross_validation' is implemented in this slice."
        )
    requested_splits = cv_splits or config.split.cv_splits
    if not config.split.stratify:
        if groups is not None:
            n_splits = min(requested_splits, pd.Series(groups).nunique())
            if n_splits < 2:
                raise ValueError("Need at least two independent patient groups for grouped CV.")
            return GroupKFold(n_splits=n_splits)
        return KFold(
            n_splits=min(requested_splits, len(y)),
            shuffle=True,
            random_state=config.split.random_state,
        )
    strata = _joint_strata(y, cohort_values, task_type)
    if groups is not None:
        group_counts = pd.DataFrame({
            "group": pd.Series(groups).reset_index(drop=True),
            "stratum": strata.reset_index(drop=True),
        }).groupby("stratum", observed=False)["group"].nunique()
        n_splits = min(requested_splits, int(group_counts.min()))
    else:
        n_splits = min(requested_splits, int(strata.value_counts().min()))
    if n_splits < 2:
        unit = "patient groups" if groups is not None else "rows"
        raise ValueError(f"Need at least two {unit} per target/hospital stratum for stratified CV.")
    if groups is not None:
        return StratifiedGroupKFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=config.split.random_state,
        )
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=config.split.random_state,
    )


def _joint_strata(y, cohorts=None, task_type="binary", max_bins=5):
    """Combine hospital with target labels (or within-hospital target quantiles)."""
    y = pd.Series(y).reset_index(drop=True)
    hospital = (
        pd.Series("all", index=y.index)
        if cohorts is None
        else pd.Series(cohorts).reset_index(drop=True).astype("string").fillna("<missing>")
    )
    if task_type in {"binary", "conditional_binary"}:
        target = y.astype("string").fillna("<missing>")
    else:
        target = pd.Series(index=y.index, dtype="string")
        for _, indices in hospital.groupby(hospital, sort=False).groups.items():
            positions = list(indices)
            values = y.iloc[positions]
            bins = min(max_bins, int(values.nunique()))
            if bins < 2:
                target.iloc[positions] = "0"
            else:
                labels = pd.qcut(
                    values.rank(method="first"), q=bins, labels=False, duplicates="drop"
                )
                target.iloc[positions] = labels.astype(str).to_numpy()
    return (hospital.astype(str) + "::" + target.astype(str)).astype("category")


def _aggregate_metrics(
    *,
    y_true,
    y_pred,
    proba: np.ndarray | None,
    classes: list[Any],
    task_type: str,
    positive_label: Any | None,
) -> Dict[str, Any]:
    if task_type == "continuous":
        rmse = _safe_metric(
            lambda actual, predicted: float(
                np.sqrt(mean_squared_error(actual, predicted))
            ),
            y_true,
            y_pred,
        )
        mae = _safe_metric(mean_absolute_error, y_true, y_pred)
        r2 = _safe_metric(r2_score, y_true, y_pred)
        return {
            "rmse": rmse,
            "neg_root_mean_squared_error": None if rmse is None else -rmse,
            "mae": mae,
            "neg_mean_absolute_error": None if mae is None else -mae,
            "r2": r2,
        }

    class_report = classification_report(
        y_true,
        y_pred,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )
    metrics: Dict[str, Any] = {
        "accuracy": _safe_metric(accuracy_score, y_true, y_pred),
        "balanced_accuracy": _safe_metric(balanced_accuracy_score, y_true, y_pred),
        "f1_macro": _safe_metric(f1_score, y_true, y_pred, average="macro"),
        "f1_weighted": _safe_metric(f1_score, y_true, y_pred, average="weighted"),
        "precision_macro": _safe_metric(
            precision_score,
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
        "recall_macro": _safe_metric(
            recall_score,
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        ),
    }
    for class_value in classes:
        class_metrics = class_report.get(str(class_value))
        if not isinstance(class_metrics, dict):
            continue
        class_key = _metric_label_key(class_value)
        metrics[f"precision_class_{class_key}"] = class_metrics.get("precision")
        metrics[f"recall_class_{class_key}"] = class_metrics.get("recall")
        metrics[f"f1_class_{class_key}"] = class_metrics.get("f1-score")
        metrics[f"support_class_{class_key}"] = class_metrics.get("support")
    if proba is None:
        return metrics

    if task_type == "binary" and len(classes) == 2:
        positive = positive_label if positive_label is not None else classes[-1]
        positive_idx = classes.index(positive) if positive in classes else 1
        y_score = proba[:, positive_idx]
        y_binary = pd.Series(y_true).map(lambda value: 1 if value == positive else 0)
        y_pred_binary = pd.Series(y_pred).map(lambda value: 1 if value == positive else 0)
        tn, fp, fn, tp = confusion_matrix(
            y_binary, y_pred_binary, labels=[0, 1]
        ).ravel()
        metrics["roc_auc"] = _safe_metric(roc_auc_score, y_true, y_score)
        metrics["average_precision"] = _safe_metric(
            average_precision_score,
            y_binary,
            y_score,
        )
        metrics["log_loss"] = _safe_metric(log_loss, y_true, proba, labels=classes)
        metrics["precision"] = _safe_metric(precision_score, y_binary, y_pred_binary, zero_division=0)
        metrics["sensitivity"] = _safe_metric(recall_score, y_binary, y_pred_binary, zero_division=0)
        metrics["specificity"] = float(tn / (tn + fp)) if (tn + fp) else None
        metrics["f2"] = _safe_metric(fbeta_score, y_binary, y_pred_binary, beta=2, zero_division=0)
        metrics["brier_score"] = _safe_metric(brier_score_loss, y_binary, y_score)
        metrics["calibration_ece"] = _expected_calibration_error(y_binary.to_numpy(), y_score)
        metrics["prevalence"] = float(y_binary.mean())
        metrics["mean_predicted_probability"] = float(np.mean(y_score))
        metrics["threshold"] = 0.5
    elif task_type == "multiclass" and len(classes) > 2:
        metrics["roc_auc_ovr"] = _safe_metric(
            roc_auc_score,
            y_true,
            proba,
            labels=classes,
            multi_class="ovr",
            average="macro",
        )
        metrics["log_loss"] = _safe_metric(log_loss, y_true, proba, labels=classes)
    return metrics


def _metrics_by_hospital(
    predictions: pd.DataFrame,
    cohort_values: pd.Series | None,
    *,
    classes: list[Any],
    task_type: str,
    positive_label: Any | None,
) -> Dict[str, Dict[str, Any]]:
    if cohort_values is None or "row_index" not in predictions:
        return {}
    row_indices = pd.Index(predictions["row_index"].tolist())
    aligned = cohort_values.reindex(row_indices).astype("string").fillna("<missing>")
    result: Dict[str, Dict[str, Any]] = {}
    for hospital in sorted(aligned.unique().tolist(), key=str):
        mask = aligned.eq(hospital).to_numpy()
        subset = predictions.loc[mask]
        result[str(hospital)] = _aggregate_metrics(
            y_true=subset["y_true"],
            y_pred=subset["y_pred"],
            proba=_prediction_probabilities(subset),
            classes=classes,
            task_type=task_type,
            positive_label=positive_label,
        )
    return result


def _expected_calibration_error(y_true: np.ndarray, y_score: np.ndarray, bins: int = 10) -> float | None:
    """Compute fixed-width expected calibration error without storing predictions."""
    y_true = np.asarray(y_true, dtype=float)
    y_score = np.asarray(y_score, dtype=float)
    if y_true.size == 0:
        return None
    edges = np.linspace(0.0, 1.0, bins + 1)
    bucket = np.minimum(np.digitize(y_score, edges[1:-1], right=False), bins - 1)
    error = 0.0
    for index in range(bins):
        selected = bucket == index
        if not np.any(selected):
            continue
        error += float(np.mean(selected)) * abs(
            float(np.mean(y_true[selected])) - float(np.mean(y_score[selected]))
        )
    return float(error)


def _metric_label_key(value: Any) -> str:
    key = "".join(
        char if char.isalnum() else "_"
        for char in str(value).strip().lower()
    ).strip("_")
    return key or "empty"


def _safe_metric(func, *args, **kwargs):
    try:
        value = func(*args, **kwargs)
    except Exception:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _predict_proba(estimator, X: pd.DataFrame) -> np.ndarray | None:
    if not hasattr(estimator, "predict_proba"):
        return None
    try:
        return estimator.predict_proba(X)
    except Exception:
        return None


def _estimator_classes(estimator) -> list[Any]:
    if hasattr(estimator, "classes_"):
        return list(estimator.classes_)
    model = getattr(estimator, "named_steps", {}).get("model")
    if model is not None and hasattr(model, "classes_"):
        return list(model.classes_)
    return []


def _prediction_probabilities(predictions: pd.DataFrame) -> np.ndarray | None:
    proba_columns = [column for column in predictions.columns if column.startswith("proba_")]
    if not proba_columns:
        return None
    return predictions[proba_columns].to_numpy()


def _probability_column_for_label(columns, label: Any) -> str | None:
    """Find a class probability column despite numeric labels like 1 vs 1.0."""
    column_names = set(columns)
    direct = f"proba_{label}"
    if direct in column_names:
        return direct
    if isinstance(label, (int, float, np.number)) and not isinstance(label, (bool, np.bool_)):
        for column in column_names:
            if not column.startswith("proba_"):
                continue
            suffix = column.removeprefix("proba_")
            try:
                if float(suffix) == float(label):
                    return column
            except ValueError:
                continue
    return None
