"""Construct benchmark-compatible preprocessing and estimator pipelines."""
from __future__ import annotations

import copy
import fnmatch

import numpy as np

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline

from bacthecom.ml_benchmark.config import _load_feature_groups
from bacthecom.ml_benchmark.feature_views import resolve_feature_view
from bacthecom.ml_benchmark.models import get_model_registry
from bacthecom.ml_benchmark.pipeline import build_benchmark_pipeline, infer_column_types
from bacthecom.ml_benchmark.types import (
    BenchmarkJob, CalibrationSpec, CorrelationFilterSpec, FeaturePolicySpec,
    FeatureSetSpec, FeatureViewSpec, TargetSpec,
)

from .data import exclude_target_like_features


class Columns(BaseEstimator, TransformerMixin):
    """Keep the exact predictors selected at fit time, in their original order."""

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        missing = set(self.columns) - set(X.columns)
        if missing:
            raise ValueError(f"Missing model inputs: {sorted(missing)}")
        return self

    def transform(self, X):
        missing = set(self.columns) - set(X.columns)
        if missing:
            raise ValueError(f"Missing model inputs: {sorted(missing)}")
        return X.loc[:, self.columns]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.columns, dtype=object)


def validate_settings(settings):
    if settings["algorithm"] not in get_model_registry():
        raise ValueError(f"Unknown benchmark algorithm: {settings['algorithm']}")
    if settings["algorithm"].startswith("dummy"):
        raise ValueError("Dummy baselines have no RFECV/Optuna model search; exclude them from training runs")
    raw = settings["benchmark_config"]
    row_filters = raw.get("row_filters", {})
    if row_filters.get("cohort_filters") or row_filters.get("feature_na_filter", {}).get("enabled"):
        raise ValueError("Benchmark row filters require an explicitly filtered training dataset")
    if settings["data"].get("weight_column"):
        raise ValueError("Weighted benchmark runs are not supported by this grouped RFECV trainer")
    calibration = settings["feature_policy"].get("calibration", {})
    if calibration.get("enabled"):
        if settings["target"].get("task_type") not in {"binary", "conditional_binary"}:
            raise ValueError("Calibration is only supported for binary training targets")
        if calibration.get("method", "sigmoid") not in {"sigmoid", "isotonic"}:
            raise ValueError("Calibration method must be 'sigmoid' or 'isotonic'")
        if int(calibration.get("cv", 3)) < 2:
            raise ValueError("Calibration CV must be at least 2")
    strategy = settings["feature_set"].get("strategy", "none")
    if strategy not in ("none", "shap_rfecv"):
        raise ValueError(
            f"Unsupported imported feature selection {strategy!r}; "
            "this trainer applies its own grouped RFECV"
        )


def candidate_columns(X, settings, group_columns=(), patterns=()):
    raw = settings["benchmark_config"]
    targets = [target["name"] for target in raw["targets"]]
    targets += settings["data"].get("target_like_columns", [])
    columns, _ = exclude_target_like_features(list(X.columns), targets, group_columns, patterns)
    view = FeatureViewSpec(**settings["feature_view"])
    columns = resolve_feature_view(columns, view, _load_feature_groups(raw)).selected_columns
    policy = settings["feature_policy"]
    columns = [column for column in columns if column not in policy.get("drop_columns", [])
               and not any(fnmatch.fnmatch(column, pattern) for pattern in policy.get("drop_patterns", []))]
    if not columns:
        raise ValueError("No predictors remain after benchmark feature view and exclusions")
    return columns


def positive_class_weight(y):
    """Return the negative/positive ratio for a binary training partition."""
    labels, counts = np.unique(np.asarray(y), return_counts=True)
    count_by_label = dict(zip(labels.tolist(), counts.tolist()))
    positives = int(count_by_label.get(1, 0))
    negatives = int(count_by_label.get(0, 0))
    if positives == 0 or negatives == 0:
        raise ValueError("Binary training partition must contain both target classes")
    return negatives / positives


def build_pipeline(X, run, cfg, columns, params, y=None):
    settings = run["benchmark"]
    policy = copy.deepcopy(settings["feature_policy"])
    correlation = {"enabled": True, "threshold": 0.99, "mode": "report_then_drop"}
    correlation.update(cfg.get("benchmark_pipeline", {}).get("correlation_filter", {}))
    policy["correlation_filter"] = CorrelationFilterSpec(**correlation)
    policy["calibration"] = CalibrationSpec(**policy.get("calibration", {}))
    policy = FeaturePolicySpec(**policy)
    job = BenchmarkJob(
        index=0, target=TargetSpec(**settings["target"]), model_name=settings["algorithm"],
        feature_policy=policy, feature_view=FeatureViewSpec(**settings["feature_view"]),
        feature_set=FeatureSetSpec(name="grouped_rfecv", strategy="none"),
    )
    numeric, categorical = infer_column_types(X[columns])
    model_params = dict(params)
    if settings["target"]["task_type"] == "binary":
        if y is None:
            raise ValueError("Binary model construction requires its training target to weight classes")
        # The ratio is recalculated from the current fit partition, so grouped
        # CV, RFECV, nested CV and the final fit each use their own target mix.
        if settings["algorithm"] in {"xgboost", "xgb"}:
            model_params["scale_pos_weight"] = positive_class_weight(y)
    model = build_benchmark_pipeline(
        job=job, model_spec=get_model_registry()[settings["algorithm"]],
        numeric_columns=numeric, categorical_columns=categorical,
        max_feature_missing_fraction=policy.max_feature_missing_fraction,
        random_state=run["seed"], n_jobs=cfg["training"]["n_cpus"], model_params=model_params,
    ).pipeline
    return Pipeline([("columns", Columns(columns)), *model.steps])
