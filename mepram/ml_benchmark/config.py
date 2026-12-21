"""Config loading and normalization for predictive ML benchmarks."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import yaml

from .types import (
    BenchmarkConfig,
    CalibrationSpec,
    CorrelationFilterSpec,
    CohortFilterRuleSpec,
    FeatureSelectionSpec,
    FeatureGroupSpec,
    FeatureNARowFilterSpec,
    FeaturePolicySpec,
    FeatureSetSpec,
    FeatureViewSpec,
    MissingDataPolicySpec,
    EvaluationSpec,
    RowFilterSpec,
    ShapRFECVSpec,
    SplitSpec,
    TargetSpec,
    TuningSpec,
)


def load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _load_targets(config: Dict[str, Any]) -> List[TargetSpec]:
    targets = []
    for item in config.get("targets", []):
        targets.append(
            TargetSpec(
                name=item["name"],
                task_type=item["type"],
                columns=list(item.get("columns", [])),
                positive_label=item.get("positive_label"),
                binary_positive_values=list(item.get("binary_positive_values", [])),
                binary_negative_label=item.get("binary_negative_label"),
                main_metric=item.get("main_metric"),
            )
        )
    if not targets:
        raise ValueError("Benchmark config must define at least one target.")
    return targets


def _load_feature_sets(config: Dict[str, Any]) -> List[FeatureSetSpec]:
    feature_sets = []
    for item in config.get(
        "feature_sets", [{"name": "all_features", "strategy": "none"}]
    ):
        feature_sets.append(
            FeatureSetSpec(
                name=item["name"],
                strategy=item.get("strategy", "none"),
                max_features=item.get("max_features"),
                selector=item.get("selector"),
            )
        )
    return feature_sets


def _load_missing_data_policies(config: Dict[str, Any]) -> List[MissingDataPolicySpec]:
    """Load optional policies; an empty list preserves legacy job matrices."""
    policies = []
    for item in config.get("missing_data_policies", []) or []:
        threshold = item.get("max_feature_missing_fraction")
        indicator_threshold = float(item.get("missing_indicator_threshold", 0.10))
        if threshold is not None and not 0.0 <= float(threshold) <= 1.0:
            raise ValueError(
                "max_feature_missing_fraction must be between 0 and 1."
            )
        if not 0.0 <= indicator_threshold <= 1.0:
            raise ValueError("missing_indicator_threshold must be between 0 and 1.")
        numeric_imputation = item.get("numeric_imputation")
        if numeric_imputation not in {None, "median", "mean", "most_frequent", "knn", "none"}:
            raise ValueError(
                f"Unsupported numeric_imputation='{numeric_imputation}'."
            )
        policies.append(
            MissingDataPolicySpec(
                name=item["name"],
                max_feature_missing_fraction=(
                    None if threshold is None else float(threshold)
                ),
                numeric_imputation=numeric_imputation,
                binary_imputation=item.get("binary_imputation", "most_frequent"),
                categorical_imputation=item.get("categorical_imputation"),
                add_missing_indicators=bool(item.get("add_missing_indicators", False)),
                missing_indicator_threshold=indicator_threshold,
                knn_neighbors=int(item.get("knn_neighbors", 10)),
                knn_weights=item.get("knn_weights", "distance"),
                compatible_models=list(item.get("compatible_models", [])),
            )
        )
    return policies


def _load_feature_groups(config: Dict[str, Any]) -> Dict[str, FeatureGroupSpec]:
    groups = {}
    for name, item in (config.get("feature_groups") or {}).items():
        groups[name] = FeatureGroupSpec(
            name=name,
            description=item.get("description"),
            alternatives=dict(item.get("alternatives", {})),
        )
    return groups


def _load_feature_views(config: Dict[str, Any]) -> List[FeatureViewSpec]:
    raw_views = config.get("feature_views") or [
        {"name": "default", "description": "Use all configured model features."}
    ]
    views = []
    for item in raw_views:
        views.append(
            FeatureViewSpec(
                name=item["name"],
                description=item.get("description"),
                include_patterns=list(item.get("include_patterns", ["*"])),
                exclude_columns=list(item.get("exclude_columns", [])),
                exclude_patterns=list(item.get("exclude_patterns", [])),
                groups=dict(item.get("groups", {})),
            )
        )
    return views


def _load_models(config: Dict[str, Any]) -> List[str]:
    models = [
        item["name"] if isinstance(item, dict) else item
        for item in config.get("models", [])
    ]
    if not models:
        raise ValueError("Benchmark config must define at least one model.")
    return models


def _load_model_feature_policies(config: Dict[str, Any]) -> Dict[str, str]:
    policies = {}
    for item in config.get("models", []):
        if isinstance(item, dict):
            policies[item["name"]] = item.get("feature_policy", "default")
        else:
            policies[item] = "default"
    return policies


def _load_feature_policies(config: Dict[str, Any]) -> Dict[str, FeaturePolicySpec]:
    raw_policies = config.get("feature_policies") or {
        "default": {
            "require_numeric": True,
            "categorical_handling": "preprocessed",
            "scale": "none",
            "impute_numeric": "median",
            "impute_categorical": "most_frequent",
            "qcut_numeric": "none",
            "qcut_bins": 4,
            "iqr_outlier_handling": "none",
            "iqr_multiplier": 3.0,
            "correlation_filter": {"enabled": False, "mode": "report_only"},
        }
    }
    policies = {}
    for name, item in raw_policies.items():
        corr = item.get("correlation_filter", {})
        calibration = item.get("calibration", {})
        policies[name] = FeaturePolicySpec(
            name=name,
            require_numeric=item.get("require_numeric", True),
            categorical_handling=item.get("categorical_handling", "preprocessed"),
            scale=item.get("scale", "none"),
            impute_numeric=item.get("impute_numeric", "median"),
            impute_categorical=item.get("impute_categorical", "most_frequent"),
            qcut_numeric=item.get("qcut_numeric", "none"),
            qcut_bins=int(item.get("qcut_bins", 4)),
            iqr_outlier_handling=item.get("iqr_outlier_handling", "none"),
            iqr_multiplier=float(item.get("iqr_multiplier", 3.0)),
            correlation_filter=CorrelationFilterSpec(
                enabled=corr.get("enabled", False),
                threshold=float(corr.get("threshold", 0.90)),
                mode=corr.get("mode", "report_only"),
                manual_groups_first=corr.get("manual_groups_first", True),
            ),
            calibration=CalibrationSpec(
                enabled=bool(calibration.get("enabled", False)),
                method=calibration.get("method", "sigmoid"),
                cv=int(calibration.get("cv", 3)),
                ensemble=bool(calibration.get("ensemble", True)),
            ),
            drop_columns=list(item.get("drop_columns", [])),
            drop_patterns=list(item.get("drop_patterns", [])),
        )
    if "default" not in policies:
        first_policy = next(iter(policies))
        policies["default"] = policies[first_policy]
    return policies


def _validate_model_feature_policies(
    models: List[str],
    model_feature_policies: Dict[str, str],
    feature_policies: Dict[str, FeaturePolicySpec],
) -> None:
    for model_name in models:
        policy_name = model_feature_policies.get(model_name, "default")
        if policy_name not in feature_policies:
            raise ValueError(
                f"Model '{model_name}' references unknown feature policy "
                f"'{policy_name}'."
            )


def _load_split(config: Dict[str, Any]) -> SplitSpec:
    raw = config.get("split", {})
    return SplitSpec(
        strategy=raw.get("strategy", "cross_validation"),
        test_size=float(raw.get("test_size", 0.20)),
        validation_size=(
            None
            if raw.get("validation_size") is None
            else float(raw.get("validation_size"))
        ),
        cv_splits=int(raw.get("cv_splits", 5)),
        random_state=int(raw.get("random_state", 42)),
        stratify=bool(raw.get("stratify", True)),
        shared_across_jobs=bool(raw.get("shared_across_jobs", False)),
        group_column=raw.get("group_column"),
    )


def _load_row_filters(config: Dict[str, Any]) -> RowFilterSpec:
    raw = config.get("row_filters") or {}
    cohort_rules = []
    for item in raw.get("cohort_filters", []) or []:
        cohort_rules.append(
            CohortFilterRuleSpec(
                name=item["name"],
                type=item["type"],
                column=item["column"],
                enabled=bool(item.get("enabled", True)),
                values=list(item.get("values", [])),
                min_count=(
                    None
                    if item.get("min_count") is None
                    else int(item.get("min_count"))
                ),
                min_fraction=(
                    None
                    if item.get("min_fraction") is None
                    else float(item.get("min_fraction"))
                ),
                drop_missing=bool(item.get("drop_missing", False)),
            )
        )

    feature_na = None
    if "feature_na_filter" in raw:
        item = raw.get("feature_na_filter") or {}
        feature_na = FeatureNARowFilterSpec(
            enabled=bool(item.get("enabled", False)),
            columns=list(item.get("columns", [])),
            include_patterns=list(item.get("include_patterns", [])),
            exclude_columns=list(item.get("exclude_columns", [])),
            exclude_patterns=list(item.get("exclude_patterns", [])),
            mode=item.get("mode", "any"),
            max_missing_fraction=(
                None
                if item.get("max_missing_fraction") is None
                else float(item.get("max_missing_fraction"))
            ),
        )
    return RowFilterSpec(cohort_rules=cohort_rules, feature_na=feature_na)


def _load_feature_selection(config: Dict[str, Any]) -> FeatureSelectionSpec:
    raw = config.get("feature_selection") or {}
    shap_raw = raw.get("shap_rfecv") or {}
    return FeatureSelectionSpec(
        cache_enabled=bool(raw.get("cache_enabled", True)),
        shap_rfecv=ShapRFECVSpec(
            cv_splits=int(shap_raw.get("cv_splits", 2)),
            step_fraction=float(shap_raw.get("step_fraction", 0.50)),
            min_features_to_select=int(shap_raw.get("min_features_to_select", 20)),
            max_shap_rows=int(shap_raw.get("max_shap_rows", 500)),
            max_selector_rows=(
                None
                if shap_raw.get("max_selector_rows") is None
                else int(shap_raw.get("max_selector_rows"))
            ),
            selector_estimator_params=dict(
                shap_raw.get("selector_estimator_params", {})
            ),
        ),
    )


def _load_tuning(config: Dict[str, Any]) -> TuningSpec:
    raw = config.get("tuning") or {}
    return TuningSpec(
        enabled=bool(raw.get("enabled", False)),
        n_trials=int(raw.get("n_trials", 25)),
        timeout_seconds=(
            None
            if raw.get("timeout_seconds") is None
            else int(raw.get("timeout_seconds"))
        ),
        cv_splits=int(raw.get("cv_splits", 3)),
        metric=raw.get("metric"),
        direction=raw.get("direction", "maximize"),
        reuse_existing=bool(raw.get("reuse_existing", True)),
        storage=raw.get("storage", "sqlite"),
        models=list(raw.get("models", [])),
    )


def _load_evaluation(config: Dict[str, Any]) -> EvaluationSpec:
    raw = config.get("evaluation") or {}
    selection_rule = raw.get("selection_rule", "one_standard_error")
    if selection_rule not in {"best_cv", "one_standard_error"}:
        raise ValueError(
            "evaluation.selection_rule must be 'best_cv' or 'one_standard_error'."
        )
    return EvaluationSpec(
        evaluate_test=bool(raw.get("evaluate_test", True)),
        selection_rule=selection_rule,
    )


def load_config(path: str | Path) -> BenchmarkConfig:
    config_path = Path(path)
    raw = load_yaml(config_path)
    models = _load_models(raw)
    model_feature_policies = _load_model_feature_policies(raw)
    feature_policies = _load_feature_policies(raw)
    _validate_model_feature_policies(models, model_feature_policies, feature_policies)
    loaded = BenchmarkConfig(
        raw=raw,
        path=config_path,
        targets=_load_targets(raw),
        models=models,
        model_feature_policies=model_feature_policies,
        feature_policies=feature_policies,
        feature_groups=_load_feature_groups(raw),
        feature_views=_load_feature_views(raw),
        feature_sets=_load_feature_sets(raw),
        missing_data_policies=_load_missing_data_policies(raw),
        split=_load_split(raw),
        row_filters=_load_row_filters(raw),
        feature_selection=_load_feature_selection(raw),
        tuning=_load_tuning(raw),
        evaluation=_load_evaluation(raw),
    )
    if (
        loaded.missing_data_policies
        and loaded.row_filters.feature_na is not None
        and loaded.row_filters.feature_na.enabled
    ):
        raise ValueError(
            "feature_na_filter removes patients and makes missing-data policies "
            "incomparable. Disable it and use max_feature_missing_fraction in "
            "missing_data_policies instead."
        )
    if loaded.split.shared_across_jobs and not loaded.split.group_column:
        raise ValueError(
            "split.group_column is required when shared_across_jobs is true."
        )
    return loaded
