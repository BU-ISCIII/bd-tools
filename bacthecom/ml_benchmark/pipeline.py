"""Leakage-safe benchmark pipeline construction.

Every data-dependent preprocessing step returned here is intended to be fitted
inside the training fold/split only. Validation and test data should only call
``transform`` through the fitted pipeline.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import List, Sequence
from uuid import uuid4

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, KNNImputer, SimpleImputer
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    RobustScaler,
    StandardScaler,
)

from .types import BenchmarkJob, ModelSpec, PipelineBuildResult, ShapRFECVSpec
from .oversampling import AdaptiveSMOTENC, MixedTypeImputer


SHAP_RFECV_CACHE_SCHEMA_VERSION = 2


def _safe_model_feature_names(names: Sequence[str]) -> list[str]:
    """Return unique feature names accepted by tree-library backends.

    One-hot encoding includes category values in column names. Clinical text
    values can contain commas, brackets, braces, quotes or colons, which are
    rejected by LightGBM's JSON feature-name parser. Keep names readable while
    replacing unsafe characters and deterministically disambiguating clashes.
    """
    result = []
    used = set()
    for position, name in enumerate(names):
        clean = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_")
        clean = clean or f"feature_{position + 1}"
        candidate = clean
        suffix = 2
        while candidate in used:
            candidate = f"{clean}_{suffix}"
            suffix += 1
        used.add(candidate)
        result.append(candidate)
    return result


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop highly correlated columns using training data only.

    Modes:
    - ``report_only``: learn/report correlations but keep all columns.
    - ``report_then_drop`` or ``auto_drop``: drop redundant columns.
    - ``disabled``: keep all columns without computing correlations.
    """

    def __init__(
        self,
        threshold: float = 0.90,
        mode: str = "report_only",
        enabled: bool = False,
    ):
        self.threshold = threshold
        self.mode = mode
        self.enabled = enabled

    def fit(self, X, y=None):
        self.feature_names_in_ = _feature_names(X)
        self.kept_indices_ = list(range(len(self.feature_names_in_)))
        self.dropped_features_ = []
        self.correlation_pairs_ = []
        self.correlation_matrix_ = pd.DataFrame()
        if not self.enabled or self.mode == "disabled" or self.threshold >= 1.0:
            return self

        frame = _as_frame(X, self.feature_names_in_)
        # Native CatBoost pipelines intentionally retain categorical strings.
        # Correlation filtering is a numeric-predictor operation; categorical
        # columns must pass through unchanged rather than being coerced.
        numeric = frame.select_dtypes(include=["number", "bool"])
        if numeric.shape[1] < 2:
            return self
        corr = numeric.corr(method="spearman").abs().fillna(0.0)
        variances = numeric.var()
        self.correlation_matrix_ = corr
        col_order = variances.sort_values(ascending=False).index.tolist()

        dropped = set()
        kept_ordered: List[str] = []
        for col in col_order:
            if col in dropped:
                continue
            kept_ordered.append(col)
            redundant = corr.index[corr[col] > self.threshold].tolist()
            for partner in redundant:
                if partner != col:
                    dropped.add(partner)

        self.dropped_features_ = [c for c in self.feature_names_in_ if c in dropped]
        self.correlation_pairs_ = _correlation_pairs(
            corr,
            self.threshold,
            variances,
            set(self.dropped_features_),
        )
        if self.mode in {"report_then_drop", "auto_drop"}:
            kept_set = set(kept_ordered)
            self.kept_indices_ = [
                idx
                for idx, name in enumerate(self.feature_names_in_)
                if name in kept_set
            ]
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, self.kept_indices_]
        return np.asarray(X)[:, self.kept_indices_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray([self.feature_names_in_[idx] for idx in self.kept_indices_])


class ConstantFeatureFilter(BaseEstimator, TransformerMixin):
    """Drop train-fitted features with one observed value before correlation."""

    def fit(self, X, y=None):
        self.feature_names_in_ = _feature_names(X)
        frame = _as_frame(X, self.feature_names_in_)
        self.n_rows_in_ = len(frame)
        self.n_unique_ = frame.nunique(dropna=False)
        self.constant_features_ = self.n_unique_.loc[self.n_unique_.le(1)].index.tolist()
        self.constant_values_ = {
            feature: (frame[feature].iloc[0] if len(frame) else np.nan)
            for feature in self.constant_features_
        }
        self.kept_indices_ = [
            index for index, name in enumerate(self.feature_names_in_)
            if name not in set(self.constant_features_)
        ]
        self.feature_names_out_ = [self.feature_names_in_[index] for index in self.kept_indices_]
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X.iloc[:, self.kept_indices_]
        return np.asarray(X)[:, self.kept_indices_]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_)


def _correlation_pairs(
    corr: pd.DataFrame,
    threshold: float,
    variances: pd.Series,
    dropped_features: set[str],
) -> list[dict[str, object]]:
    pairs: list[dict[str, object]] = []
    columns = list(corr.columns)
    for left_idx, left in enumerate(columns):
        for right in columns[left_idx + 1 :]:
            value = float(corr.loc[left, right])
            if value > threshold:
                left_variance = float(variances.get(left, np.nan))
                right_variance = float(variances.get(right, np.nan))
                higher_variance_feature = (
                    left if left_variance >= right_variance else right
                )
                pairs.append(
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
    return sorted(pairs, key=lambda item: item["abs_spearman"], reverse=True)


class ShapRFECVSelector(BaseEstimator, TransformerMixin):
    """Train-fitted SHAP recursive feature elimination with internal CV.

    The selector is itself a pipeline step, so sklearn fits it only on the
    current training split. Validation/test rows only pass through transform.
    """

    def __init__(
        self,
        strategy: str = "none",
        max_features: int | None = None,
        estimator=None,
        task_type: str = "binary",
        cv_splits: int = 2,
        step_fraction: float = 0.50,
        min_features_to_select: int = 20,
        max_shap_rows: int = 500,
        max_selector_rows: int | None = None,
        selector_estimator_params: dict | None = None,
        random_state: int = 42,
        cache_dir: str | None = None,
        cache_key: str | None = None,
    ):
        self.strategy = strategy
        self.max_features = max_features
        self.estimator = estimator
        self.task_type = task_type
        self.cv_splits = cv_splits
        self.step_fraction = step_fraction
        self.min_features_to_select = min_features_to_select
        self.max_shap_rows = max_shap_rows
        self.max_selector_rows = max_selector_rows
        self.selector_estimator_params = selector_estimator_params
        self.random_state = random_state
        self.cache_dir = cache_dir
        self.cache_key = cache_key

    def fit(self, X, y=None):
        self.feature_names_in_ = _feature_names(X)
        self.selected_features_ = list(self.feature_names_in_)
        self.dropped_features_ = []
        self.history_ = []
        self.status_ = "not_configured"
        self.cache_status_ = "not_applicable"
        self.cache_path_ = None
        self.ranking_features_ = list(self.feature_names_in_)
        self.ranking_importances_ = [
            {"feature": feature, "mean_abs_shap": None}
            for feature in self.feature_names_in_
        ]
        self.best_score_ = None
        self.selector_rows_ = None
        self.selector_estimator_params_ = dict(self.selector_estimator_params or {})
        if self.strategy in {"none", "all"}:
            return self
        if self.strategy != "shap_rfecv":
            self.status_ = "unsupported_strategy"
            return self
        if self.estimator is None or y is None:
            self.status_ = "missing_estimator_or_target"
            return self

        frame = _as_frame(X, self.feature_names_in_)

        selector_frame, selector_y = self._selector_training_data(frame, y)
        self.selector_rows_ = len(selector_frame)
        cached = self._load_cache(frame, y)
        if cached is None:
            cached = self._fit_rfecv(selector_frame, selector_y)
            self._write_cache(cached)
        else:
            self.cache_status_ = "hit"

        self.history_ = cached.get("history", [])
        self.ranking_features_ = [
            feature
            for feature in cached.get("ranking_features", [])
            if feature in self.feature_names_in_
        ]
        self.ranking_importances_ = self._cached_ranking_importances(cached)
        self.best_score_ = cached.get("best_score")
        if not self.ranking_features_:
            self.status_ = "empty_cached_ranking"
            return self

        self.selected_features_ = self._apply_max_feature_cap(self.ranking_features_)
        selected_set = set(self.selected_features_)
        self.dropped_features_ = [
            feature for feature in self.feature_names_in_ if feature not in selected_set
        ]
        self.status_ = "completed"
        return self

    def _fit_rfecv(self, frame: pd.DataFrame, y) -> dict[str, object]:
        target_count = self._rfecv_target_feature_count(len(self.feature_names_in_))
        current_features = list(self.feature_names_in_)
        best_features = current_features
        best_score = -np.inf
        round_idx = 0

        while True:
            score = self._cv_score(frame[current_features], y)
            importances = self._shap_importance(frame[current_features], y)
            if score is not None and score > best_score:
                best_score = score
                best_features = list(current_features)
            self.history_.append(
                {
                    "round": round_idx,
                    "n_features": len(current_features),
                    "cv_score": score,
                    "best_score_so_far": None if best_score == -np.inf else best_score,
                    "metric_delta": None,
                    "removed_features": [],
                }
            )
            if len(self.history_) > 1 and score is not None:
                previous = self.history_[-2].get("cv_score")
                if previous is not None:
                    self.history_[-1]["metric_delta"] = float(score - previous)
            if len(current_features) <= target_count:
                break
            if importances.empty:
                self.status_ = "shap_importance_failed"
                break

            remove_count = min(
                len(current_features) - target_count,
                max(1, int(len(current_features) * self.step_fraction)),
            )
            removed = importances.tail(remove_count)["feature"].tolist()
            current_features = [f for f in current_features if f not in set(removed)]
            self.history_[-1]["removed_features"] = removed
            round_idx += 1

        final_importances = self._shap_importance(frame[best_features], y)
        if final_importances.empty:
            ranking_features = list(best_features)
            ranking_importances = [
                {"feature": feature, "mean_abs_shap": None}
                for feature in ranking_features
            ]
        else:
            ranking_features = final_importances["feature"].tolist()
            ranking_importances = final_importances[
                ["feature", "mean_abs_shap"]
            ].to_dict(orient="records")
        self.cache_status_ = "created"
        return {
            "schema_version": SHAP_RFECV_CACHE_SCHEMA_VERSION,
            "ranking_features": ranking_features,
            "ranking_importances": ranking_importances,
            "history": self.history_,
            "best_score": None if best_score == -np.inf else float(best_score),
            "best_feature_count": len(best_features),
            "metadata": {
                "schema_version": SHAP_RFECV_CACHE_SCHEMA_VERSION,
                "input_feature_count": len(self.feature_names_in_),
                "selector_rows": len(frame),
                "cv_splits": self.cv_splits,
                "step_fraction": self.step_fraction,
                "min_features_to_select": self.min_features_to_select,
                "max_features_cap": self.max_features,
                "max_shap_rows": self.max_shap_rows,
                "max_selector_rows": self.max_selector_rows,
                "selector_estimator": self.estimator.__class__.__name__,
                "selector_estimator_params": self.selector_estimator_params_,
            },
        }

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X[self.selected_features_]
        indices = [
            self.feature_names_in_.index(feature) for feature in self.selected_features_
        ]
        return np.asarray(X)[:, indices]

    def get_feature_names_out(self, input_features=None):
        return np.asarray(getattr(self, "selected_features_", input_features))

    def _rfecv_target_feature_count(self, n_features: int) -> int:
        return max(1, min(self.min_features_to_select, n_features))

    def _apply_max_feature_cap(self, ranking_features: list[str]) -> list[str]:
        if self.max_features is None:
            return list(ranking_features)
        return list(ranking_features[: max(1, int(self.max_features))])

    def _cached_ranking_importances(
        self,
        cached: dict[str, object],
    ) -> list[dict[str, object]]:
        ranking_importances = cached.get("ranking_importances") or []
        scores_by_feature = {
            str(item.get("feature")): item.get("mean_abs_shap")
            for item in ranking_importances
            if isinstance(item, dict) and item.get("feature") is not None
        }
        return [
            {
                "feature": feature,
                "mean_abs_shap": scores_by_feature.get(feature),
            }
            for feature in self.ranking_features_
        ]

    def _load_cache(self, X: pd.DataFrame, y) -> dict[str, object] | None:
        cache_path = self._cache_path(X, y)
        if cache_path is None or not cache_path.exists():
            self.cache_status_ = "miss" if cache_path is not None else "disabled"
            return None
        self.cache_path_ = str(cache_path)
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            self.cache_status_ = "invalid_json"
            return None

    def _write_cache(self, payload: dict[str, object]) -> None:
        if self.cache_path_ is None:
            return
        cache_path = Path(self.cache_path_)
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = cache_path.with_name(
            f".{cache_path.name}.{os.getpid()}.{uuid4().hex}.tmp"
        )
        temp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temp_path.replace(cache_path)

    def _cache_path(self, X: pd.DataFrame, y) -> Path | None:
        if not self.cache_dir or not self.cache_key:
            return None
        digest = _selection_fingerprint(
            X=X,
            y=y,
            task_type=self.task_type,
            cv_splits=self.cv_splits,
            step_fraction=self.step_fraction,
            min_features_to_select=self.min_features_to_select,
            max_shap_rows=self.max_shap_rows,
            max_selector_rows=self.max_selector_rows,
            selector_estimator_params=self.selector_estimator_params_,
            estimator=self.estimator,
        )
        path = Path(self.cache_dir) / f"{self.cache_key}__{digest}.json"
        self.cache_path_ = str(path)
        return path

    def _selector_estimator(self):
        estimator = clone(self.estimator)
        params = estimator.get_params(deep=False)
        capped = {}
        if "n_estimators" in params:
            capped["n_estimators"] = min(int(params.get("n_estimators") or 100), 100)
        if "iterations" in params:
            capped["iterations"] = min(int(params.get("iterations") or 100), 100)
        if "max_iter" in params:
            capped["max_iter"] = min(int(params.get("max_iter") or 1000), 1000)
        if capped:
            estimator.set_params(**capped)
        if self.selector_estimator_params_:
            valid_params = estimator.get_params(deep=False)
            overrides = {
                key: value
                for key, value in self.selector_estimator_params_.items()
                if key in valid_params
            }
            if overrides:
                estimator.set_params(**overrides)
        return estimator

    def _selector_training_data(
        self,
        X: pd.DataFrame,
        y,
    ) -> tuple[pd.DataFrame, pd.Series]:
        # Pipeline samplers can replace or extend the feature index while
        # preserving the target Series' original labels. At this point X and y
        # are aligned by row position, so rebuild the target on X's index
        # positionally instead of allowing pandas to align by stale labels.
        y_values = y.to_numpy() if isinstance(y, pd.Series) else np.asarray(y)
        if len(y_values) != len(X):
            raise ValueError(
                "Feature selection received different row counts for X and y: "
                f"{len(X)} and {len(y_values)}."
            )
        y_series = pd.Series(y_values, index=X.index)
        if self.max_selector_rows is None or len(X) <= self.max_selector_rows:
            return X, y_series

        sample_size = max(1, int(self.max_selector_rows))
        sampled_indices = []
        for _, class_indices in y_series.groupby(y_series, observed=True).groups.items():
            class_indices = list(class_indices)
            n_class = min(
                len(class_indices),
                max(1, round(sample_size * len(class_indices) / len(X))),
            )
            sampled_indices.extend(
                pd.Series(class_indices).sample(
                    n=n_class,
                    random_state=self.random_state,
                )
            )
        sampled_indices = pd.Index(sampled_indices)
        if len(sampled_indices) > sample_size:
            sampled_indices = pd.Index(
                pd.Series(sampled_indices).sample(
                    n=sample_size,
                    random_state=self.random_state,
                )
            )
        sampled_indices = sampled_indices.sort_values()
        return X.loc[sampled_indices], y_series.loc[sampled_indices]

    def _cv_score(self, X: pd.DataFrame, y) -> float | None:
        y_series = pd.Series(y)
        splitter = _selector_splitter(
            y_series, self.cv_splits, self.random_state
        )
        if splitter is None:
            return None
        scores = []
        for train_idx, validation_idx in splitter.split(X, y_series):
            estimator = self._selector_estimator()
            estimator.fit(X.iloc[train_idx], y_series.iloc[train_idx])
            y_true = y_series.iloc[validation_idx]
            if self.task_type == "binary" and hasattr(estimator, "predict_proba"):
                proba = estimator.predict_proba(X.iloc[validation_idx])
                scores.append(roc_auc_score(y_true, proba[:, 1]))
            else:
                y_pred = np.asarray(estimator.predict(X.iloc[validation_idx])).ravel()
                scores.append(f1_score(y_true, y_pred, average="macro"))
        return float(np.mean(scores)) if scores else None

    def _shap_importance(self, X: pd.DataFrame, y) -> pd.DataFrame:
        try:
            import shap

            estimator = self._selector_estimator()
            estimator.fit(X, y)
            sample = X.sample(
                n=min(len(X), self.max_shap_rows),
                random_state=self.random_state,
            )
            explainer = shap.Explainer(estimator, sample)
            values = explainer(sample).values
            if isinstance(values, list):
                values = np.asarray(values)
            values = np.asarray(values)
            if values.ndim == 3:
                importance = np.abs(values).mean(axis=(0, 2))
            else:
                importance = np.abs(values).mean(axis=0)
            return pd.DataFrame(
                {"feature": list(X.columns), "mean_abs_shap": importance}
            ).sort_values("mean_abs_shap", ascending=False)
        except Exception as exc:
            self.shap_error_ = str(exc)
            return pd.DataFrame(columns=["feature", "mean_abs_shap"])


class BenchmarkPreprocessor(BaseEstimator, TransformerMixin):
    """Model-aware tabular preprocessing fitted inside each benchmark split.

    Supported policies:
    - ``categorical_handling='one_hot'``: impute categoricals then one-hot encode.
    - ``categorical_handling='native'``: impute categoricals and return a
      pandas DataFrame so CatBoost can receive native categorical columns.
    - ``scale='none'|'standard'|'minmax'|'robust'``: scale numeric columns only
      when requested.
    """

    def __init__(
        self,
        numeric_columns: Sequence[str],
        categorical_columns: Sequence[str],
        categorical_handling: str,
        scale: str,
        impute_numeric: str = "median",
        impute_categorical: str = "most_frequent",
        max_feature_missing_fraction: float | None = None,
        qcut_numeric: str = "none",
        qcut_bins: int = 4,
        iqr_outlier_handling: str = "none",
        iqr_multiplier: float = 3.0,
        add_missingness_mask: bool = False,
        n_jobs: int = 1,
    ):
        self.numeric_columns = numeric_columns
        self.categorical_columns = categorical_columns
        self.categorical_handling = categorical_handling
        self.scale = scale
        self.impute_numeric = impute_numeric
        self.impute_categorical = impute_categorical
        self.max_feature_missing_fraction = max_feature_missing_fraction
        self.qcut_numeric = qcut_numeric
        self.qcut_bins = qcut_bins
        self.iqr_outlier_handling = iqr_outlier_handling
        self.iqr_multiplier = iqr_multiplier
        self.add_missingness_mask = add_missingness_mask
        self.n_jobs = n_jobs

    def fit(self, X, y=None):
        # Called by sklearn Pipeline.fit on training rows only. Everything
        # learned here is later reused by transform on validation/test rows.
        input_numeric_columns = list(self.numeric_columns)
        input_categorical_columns = list(self.categorical_columns)
        X = _as_frame(X, input_numeric_columns + input_categorical_columns)
        available_columns = set(X.columns)
        numeric_columns = [
            col for col in input_numeric_columns if col in available_columns
        ]
        categorical_columns = [
            col for col in input_categorical_columns if col in available_columns
        ]
        self.dropped_missing_features_ = [
            col for col in input_numeric_columns + input_categorical_columns
            if col not in available_columns
        ]
        newly_dropped = []
        if self.max_feature_missing_fraction is not None:
            threshold = float(self.max_feature_missing_fraction)
            if not 0 <= threshold <= 1:
                raise ValueError("max_feature_missing_fraction must be between 0 and 1.")
            missing = X.isna().mean()
            newly_dropped = [col for col in X.columns if missing[col] > threshold]
            self.dropped_missing_features_.extend(newly_dropped)
            numeric_columns = [col for col in numeric_columns if col not in newly_dropped]
            categorical_columns = [col for col in categorical_columns if col not in newly_dropped]
        self.input_missing_counts_ = X.isna().sum().to_dict()
        self.numeric_missing_count_ = int(X[numeric_columns].isna().sum().sum())
        self.categorical_missing_count_ = int(X[categorical_columns].isna().sum().sum())
        if not numeric_columns and not categorical_columns:
            raise ValueError("Missingness threshold removed every predictor.")
        self.numeric_columns_ = numeric_columns
        self.categorical_columns_ = categorical_columns
        self.mask_source_columns_ = [
            column for column in numeric_columns + categorical_columns if column in X.columns
        ]
        if self.add_missingness_mask:
            self.mask_columns_ = [f"missing__{column}" for column in self.mask_source_columns_]
        else:
            self.mask_columns_ = []
        self.numeric_pipeline_ = NumericFeatureBuilder(
            impute_numeric=self.impute_numeric,
            scale=self.scale,
            qcut_numeric=self.qcut_numeric,
            qcut_bins=self.qcut_bins,
            iqr_outlier_handling=self.iqr_outlier_handling,
            iqr_multiplier=self.iqr_multiplier,
            n_jobs=self.n_jobs,
        )
        self.numeric_pipeline_.fit(X[numeric_columns], y)

        self.categorical_imputer_ = None
        self.one_hot_encoder_ = None
        if categorical_columns:
            self.categorical_imputer_ = _simple_imputer(
                strategy=self.impute_categorical
            )
            cat_frame = X[categorical_columns].where(
                X[categorical_columns].notna(), np.nan
            )
            cat_values = self.categorical_imputer_.fit_transform(cat_frame)
            if self.categorical_handling == "one_hot":
                self.one_hot_encoder_ = _one_hot_encoder()
                self.one_hot_encoder_.fit(cat_values)
            elif self.categorical_handling == "native":
                pass
            elif self.categorical_handling == "preprocessed":
                raise ValueError(
                    "Categorical columns were found, but the feature policy expects "
                    "preprocessed numeric features. Use categorical_handling='one_hot' "
                    "or 'native', or fix the preprocessing output."
                )
            else:
                raise ValueError(
                    f"Unsupported categorical_handling='{self.categorical_handling}'."
                )

        numeric_names = self.numeric_pipeline_.get_feature_names_out(
            numeric_columns
        ).tolist()
        if self.categorical_handling == "one_hot" and self.one_hot_encoder_ is not None:
            categorical_names = self.one_hot_encoder_.get_feature_names_out(
                categorical_columns
            ).tolist()
        elif self.categorical_handling == "native":
            categorical_names = categorical_columns
        else:
            categorical_names = []
        self.original_feature_names_out_ = numeric_names + categorical_names + self.mask_columns_
        self.feature_names_out_ = _safe_model_feature_names(
            self.original_feature_names_out_
        )
        return self

    def transform(self, X):
        # Called by Pipeline.predict/predict_proba for validation/test rows.
        # Use the already-fitted numeric pipeline, imputer, and encoder only.
        numeric_columns = list(self.numeric_columns_)
        categorical_columns = list(self.categorical_columns_)
        X = _as_frame(X, numeric_columns + categorical_columns)
        numeric = self.numeric_pipeline_.transform(X[numeric_columns])
        numeric_df = _as_frame(
            numeric,
            self.numeric_pipeline_.get_feature_names_out(numeric_columns),
        )
        numeric_df.index = X.index
        if not categorical_columns:
            if self.add_missingness_mask:
                mask = X[self.mask_source_columns_].notna().astype(float)
                mask.columns = self.mask_columns_
                output = pd.concat([numeric_df, mask], axis=1)
            else:
                output = numeric_df
            output.columns = self.feature_names_out_
            return output

        cat_frame = X[categorical_columns].where(X[categorical_columns].notna(), np.nan)
        cat_values = self.categorical_imputer_.transform(cat_frame)
        if self.categorical_handling == "native":
            categorical_df = pd.DataFrame(
                cat_values,
                columns=categorical_columns,
                index=X.index,
            ).astype(str)
        elif self.categorical_handling == "one_hot":
            encoded = self.one_hot_encoder_.transform(cat_values)
            categorical_df = pd.DataFrame(
                encoded,
                columns=self.one_hot_encoder_.get_feature_names_out(
                    categorical_columns
                ),
                index=X.index,
            )
        else:
            categorical_df = pd.DataFrame(index=X.index)
        output = pd.concat([numeric_df, categorical_df], axis=1)
        if self.add_missingness_mask:
            mask = X[self.mask_source_columns_].notna().astype(float)
            mask.columns = self.mask_columns_
            output = pd.concat([output, mask], axis=1)
        output.columns = self.feature_names_out_
        return output

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_)


class NumericFeatureBuilder(BaseEstimator, TransformerMixin):
    """Train-fitted numeric preprocessing for benchmark pipelines."""

    def __init__(
        self,
        impute_numeric: str = "median",
        scale: str = "none",
        qcut_numeric: str = "none",
        qcut_bins: int = 4,
        iqr_outlier_handling: str = "none",
        iqr_multiplier: float = 3.0,
        n_jobs: int = 1,
    ):
        self.impute_numeric = impute_numeric
        self.scale = scale
        self.qcut_numeric = qcut_numeric
        self.qcut_bins = qcut_bins
        self.iqr_outlier_handling = iqr_outlier_handling
        self.iqr_multiplier = iqr_multiplier
        self.n_jobs = n_jobs

    def fit(self, X, y=None):
        X = (
            _as_frame(X, _feature_names(X))
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )
        self.feature_names_in_ = list(X.columns)
        if not self.feature_names_in_:
            self.iqr_bounds_ = {}
            self.qcut_bins_ = {}
            self.imputer_ = None
            self.scaler_ = None
            self.feature_names_out_ = []
            return self

        self.iqr_bounds_ = {}
        if self.iqr_outlier_handling == "train_fit":
            for column in self.feature_names_in_:
                series = X[column].dropna()
                if series.empty:
                    continue
                q1 = series.quantile(0.25)
                q3 = series.quantile(0.75)
                iqr = q3 - q1
                if iqr <= 0:
                    continue
                self.iqr_bounds_[column] = (
                    q1 - self.iqr_multiplier * iqr,
                    q3 + self.iqr_multiplier * iqr,
                )
        elif self.iqr_outlier_handling != "none":
            raise ValueError(
                "Unsupported iqr_outlier_handling="
                f"'{self.iqr_outlier_handling}'. Use 'none' or 'train_fit'."
            )

        cleaned = self._apply_iqr(X)
        self.iqr_replaced_counts_ = {
            column: int(((X[column] < lower) | (X[column] > upper)).sum())
            for column, (lower, upper) in self.iqr_bounds_.items()
        }
        self.qcut_bins_ = {}
        if self.qcut_numeric in {"append", "replace"}:
            for column in self.feature_names_in_:
                series = cleaned[column].dropna()
                if series.empty or series.nunique(dropna=True) < self.qcut_bins:
                    self.qcut_bins_[column] = []
                    continue
                try:
                    _, bins = pd.qcut(
                        series,
                        q=self.qcut_bins,
                        labels=False,
                        duplicates="drop",
                        retbins=True,
                    )
                except ValueError:
                    bins = []
                self.qcut_bins_[column] = [float(value) for value in bins]
        elif self.qcut_numeric != "none":
            raise ValueError(
                f"Unsupported qcut_numeric='{self.qcut_numeric}'. "
                "Use one of: none, append, replace."
            )

        expanded = self._append_qcut(cleaned)
        if self.impute_numeric == "native_nan":
            if self.scale != "none":
                raise ValueError("native_nan requires scale='none'")
            self.imputer_ = None
            self.scaler_ = None
            imputed = expanded.to_numpy(dtype=float)
        else:
            self.imputer_ = _simple_imputer(
                strategy=self.impute_numeric,
                n_jobs=self.n_jobs,
            )
            if self.impute_numeric == "mice":
                # IterativeImputer can extrapolate wildly on highly collinear
                # clinical variables. Keep imputations within the finite range
                # observed in the training fold; this is train-fitted and also
                # prevents overflow reaching downstream estimators.
                finite_values = expanded.replace([np.inf, -np.inf], np.nan)
                lower = finite_values.min(axis=0, skipna=True).to_numpy(dtype=float)
                upper = finite_values.max(axis=0, skipna=True).to_numpy(dtype=float)
                lower = np.where(np.isfinite(lower), lower, -1.0e12)
                upper = np.where(np.isfinite(upper), upper, 1.0e12)
                # IterativeImputer rejects constant columns when their fitted
                # bounds are equal. Keep the observed value as the lower bound
                # and open the interval by one representable float.
                upper = np.where(
                    upper <= lower,
                    np.nextafter(lower, np.inf),
                    upper,
                )
                self.imputer_.set_params(min_value=lower, max_value=upper)
            imputed = self.imputer_.fit_transform(expanded)
            self.scaler_ = _numeric_scaler(self.scale)
            if self.scaler_ is not None:
                self.scaler_.fit(imputed)
        self.feature_names_out_ = list(expanded.columns)
        return self

    def transform(self, X):
        # Apply train-fitted IQR bounds, qcut bins, imputer values, and scaler
        # parameters. This method must not learn from validation/test rows.
        X = (
            _as_frame(X, self.feature_names_in_)
            .apply(pd.to_numeric, errors="coerce")
            .replace([np.inf, -np.inf], np.nan)
        )
        if not self.feature_names_out_:
            return pd.DataFrame(index=X.index)

        expanded = self._append_qcut(self._apply_iqr(X))
        imputed = expanded.to_numpy(dtype=float) if self.imputer_ is None else self.imputer_.transform(expanded)
        if self.scaler_ is not None:
            imputed = self.scaler_.transform(imputed)
        return pd.DataFrame(imputed, columns=self.feature_names_out_, index=X.index)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(self.feature_names_out_)

    def _apply_iqr(self, X: pd.DataFrame) -> pd.DataFrame:
        cleaned = X.copy()
        for column, (lower, upper) in self.iqr_bounds_.items():
            mask = (cleaned[column] < lower) | (cleaned[column] > upper)
            cleaned.loc[mask, column] = np.nan
        return cleaned

    def _append_qcut(self, X: pd.DataFrame) -> pd.DataFrame:
        if not self.qcut_bins_:
            return X.copy()
        qcut_columns = {}
        for column, bins in self.qcut_bins_.items():
            if len(bins) < 2:
                continue
            qcut_column = f"{column}_qcut"
            encoded = pd.cut(
                X[column],
                bins=bins,
                labels=False,
                include_lowest=True,
            )
            qcut_columns[qcut_column] = encoded.astype(float)
        if not qcut_columns:
            return X.copy()
        qcut_frame = pd.DataFrame(qcut_columns, index=X.index)
        if self.qcut_numeric == "replace":
            source_columns = {
                column for column, bins in self.qcut_bins_.items() if len(bins) >= 2
            }
            return pd.concat([X.drop(columns=source_columns), qcut_frame], axis=1)
        return pd.concat([X.copy(), qcut_frame], axis=1)


def build_benchmark_pipeline(
    *,
    job: BenchmarkJob,
    model_spec: ModelSpec,
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
    max_feature_missing_fraction: float | None = None,
    random_state: int,
    n_jobs: int,
    model_params: dict | None = None,
    feature_selection: ShapRFECVSpec | None = None,
    feature_selection_estimator_params: dict | None = None,
    feature_selection_cache_dir: str | None = None,
    feature_selection_cache_key: str | None = None,
    autoencoder_options: dict | None = None,
) -> PipelineBuildResult:
    """Build a leakage-safe sklearn pipeline for one benchmark job."""
    notes: List[str] = []
    numeric_columns = list(numeric_columns)
    categorical_columns = list(categorical_columns)
    shap_rfecv = feature_selection or ShapRFECVSpec()

    categorical_handling = job.feature_policy.categorical_handling
    if job.encoder_architecture != "none" and categorical_handling == "native":
        categorical_handling = "one_hot"
        notes.append("Encoder jobs force one-hot categorical preprocessing before the numeric encoder.")

    preprocessor = build_preprocessor(
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        categorical_handling=categorical_handling,
        scale=job.feature_policy.scale,
        impute_numeric=job.feature_policy.impute_numeric,
        impute_categorical=job.feature_policy.impute_categorical,
        max_feature_missing_fraction=max_feature_missing_fraction,
        qcut_numeric=job.feature_policy.qcut_numeric,
        qcut_bins=job.feature_policy.qcut_bins,
        iqr_outlier_handling=job.feature_policy.iqr_outlier_handling,
        iqr_multiplier=job.feature_policy.iqr_multiplier,
        add_missingness_mask=job.missingness_indicators,
        n_jobs=n_jobs,
    )
    base_estimator = model_spec.build_estimator(
        task_type=("binary" if job.target.task_type == "conditional_binary" else job.target.task_type),
        random_state=random_state,
        n_jobs=n_jobs,
        **(model_params or {}),
    )
    final_estimator = _maybe_calibrated_estimator(
        base_estimator,
        method=job.feature_policy.calibration.method,
        cv=job.feature_policy.calibration.cv,
        ensemble=job.feature_policy.calibration.ensemble,
        enabled=job.feature_policy.calibration.enabled,
    )
    corr = job.feature_policy.correlation_filter
    if corr.manual_groups_first:
        notes.append("Manual feature groups are resolved before correlation filtering.")
    if job.feature_policy.categorical_handling == "native" and categorical_columns:
        notes.append(
            "Native categorical columns are kept through preprocessing; CatBoost "
            "receives their column names during fit."
        )
    if job.feature_set.strategy == "shap_rfecv":
        notes.append("SHAP-RFECV feature selection is fitted inside each split.")
    elif job.feature_set.strategy != "none":
        notes.append(f"Feature-selection strategy '{job.feature_set.strategy}' is unsupported.")
    if job.feature_policy.calibration.enabled:
        notes.append(
            "CalibratedClassifierCV wraps the final estimator and is fitted inside "
            "each training split."
        )
    if job.encoder_architecture != "none":
        notes.append(
            f"{job.encoder_architecture} autoencoder with {job.representation_strategy} "
            "representation is fitted inside each training split."
        )

    steps = []
    if job.oversampling == "smotenc":
        if job.encoder_architecture != "none":
            raise ValueError(
                "SMOTENC and fold-fitted autoencoders cannot currently be combined: "
                "SMOTENC would erase the original missingness mask before encoding."
            )
        if job.target.task_type not in {"binary", "multiclass", "conditional_binary"}:
            raise ValueError("SMOTENC is only available for classification targets")
        if not categorical_columns:
            raise ValueError("SMOTENC requires at least one categorical predictor in the selected feature view")
        steps.extend([
            ("smotenc_impute", MixedTypeImputer(
                numeric_columns=numeric_columns,
                categorical_columns=categorical_columns,
                numeric_strategy=job.feature_policy.impute_numeric,
                max_feature_missing_fraction=max_feature_missing_fraction,
            )),
            ("smotenc", AdaptiveSMOTENC(
                categorical_columns=categorical_columns,
                sampling_strategy=job.oversampling_strategy,
                k_neighbors=job.smotenc_k_neighbors,
                random_state=random_state,
            )),
        ])
    steps.extend([
            ("preprocess", preprocessor),
            *([] if job.encoder_architecture == "none" else [("autoencoder", _build_autoencoder(job, random_state, config_options=autoencoder_options))]),
            ("constant_features", ConstantFeatureFilter()),
            (
                "correlation_filter",
                CorrelationFilter(
                    threshold=corr.threshold,
                    mode=corr.mode,
                    enabled=corr.enabled,
                ),
            ),
            (
                "feature_selection",
                ShapRFECVSelector(
                    strategy=job.feature_set.strategy,
                    max_features=job.feature_set.max_features,
                    estimator=base_estimator,
                    task_type=("binary" if job.target.task_type == "conditional_binary" else job.target.task_type),
                    cv_splits=shap_rfecv.cv_splits,
                    step_fraction=shap_rfecv.step_fraction,
                    min_features_to_select=shap_rfecv.min_features_to_select,
                    max_shap_rows=shap_rfecv.max_shap_rows,
                    max_selector_rows=shap_rfecv.max_selector_rows,
                    selector_estimator_params=feature_selection_estimator_params,
                    random_state=random_state,
                    cache_dir=feature_selection_cache_dir,
                    cache_key=feature_selection_cache_key,
                ),
            ),
            ("model", final_estimator),
        ])
    if job.oversampling == "smotenc":
        try:
            from imblearn.pipeline import Pipeline as ImbalancedPipeline
        except ImportError as error:
            raise ImportError("SMOTENC runs require imbalanced-learn to be installed") from error
        pipeline = ImbalancedPipeline(steps=steps)
    else:
        pipeline = Pipeline(steps=steps)
    return PipelineBuildResult(
        pipeline=pipeline,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        notes=notes,
    )


def _maybe_calibrated_estimator(
    estimator,
    *,
    enabled: bool,
    method: str,
    cv: int,
    ensemble: bool,
):
    if not enabled:
        return estimator
    kwargs = {
        "method": method,
        "cv": int(cv),
        "ensemble": bool(ensemble),
    }
    try:
        return CalibratedClassifierCV(estimator=estimator, **kwargs)
    except TypeError:
        kwargs.pop("ensemble", None)
        return CalibratedClassifierCV(base_estimator=estimator, **kwargs)


def build_preprocessor(
    *,
    numeric_columns: Sequence[str],
    categorical_columns: Sequence[str],
    categorical_handling: str,
    scale: str,
    impute_numeric: str = "median",
    impute_categorical: str = "most_frequent",
    max_feature_missing_fraction: float | None = None,
    qcut_numeric: str = "none",
    qcut_bins: int = 4,
    iqr_outlier_handling: str = "none",
    iqr_multiplier: float = 3.0,
    add_missingness_mask: bool = False,
    n_jobs: int = 1,
) -> BenchmarkPreprocessor:
    return BenchmarkPreprocessor(
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        categorical_handling=categorical_handling,
        scale=scale,
        impute_numeric=impute_numeric,
        impute_categorical=impute_categorical,
        max_feature_missing_fraction=max_feature_missing_fraction,
        qcut_numeric=qcut_numeric,
        qcut_bins=qcut_bins,
        iqr_outlier_handling=iqr_outlier_handling,
        iqr_multiplier=iqr_multiplier,
        add_missingness_mask=add_missingness_mask,
        n_jobs=n_jobs,
    )


def _build_autoencoder(job: BenchmarkJob, random_state: int, config_options: dict | None = None):
    from .autoencoder import AutoencoderTransformer

    options = config_options or {}
    return AutoencoderTransformer(
        architecture=job.encoder_architecture,
        strategy=job.representation_strategy,
        latent_dimension=job.latent_dimension,
        hidden_dimensions=tuple(options.get("hidden_dimensions", [128, 64])),
        corruption_rate=job.corruption_rate,
        dropout=float(options.get("dropout", 0.0)),
        learning_rate=float(options.get("learning_rate", 0.001)),
        batch_size=options.get("batch_size", 128),
        max_epochs=int(options.get("max_epochs", 150)),
        early_stopping_patience=int(options.get("early_stopping_patience", 20)),
        random_state=random_state,
        mortality_loss_weight=job.mortality_loss_weight,
        preserve_observed_values=bool(options.get("preserve_observed_values", True)),
    )


def infer_column_types(
    df: pd.DataFrame,
    categorical_columns: Sequence[str] | None = None,
) -> tuple[List[str], List[str]]:
    """Infer column groups, honoring explicit domain types from benchmark config.

    CSV readers commonly parse binary and ordinal clinical fields as numeric.
    Configured categorical columns therefore take precedence over pandas dtype,
    except for binary numeric indicators, which must remain single columns.
    Any selected columns not declared categorical retain dtype-based inference.
    """
    def is_binary_numeric(column: str) -> bool:
        values = df[column].dropna()
        if values.empty or values.nunique() > 2:
            return False
        converted = pd.to_numeric(values, errors="coerce")
        return converted.notna().all()

    if categorical_columns is not None:
        configured = set(categorical_columns)
        categorical = [
            col for col in df.columns
            if (
                (col in configured and not is_binary_numeric(col))
                or (
                    str(df[col].dtype) in {"object", "category"}
                    and not is_binary_numeric(col)
                )
            )
        ]
        categorical_set = set(categorical)
        numeric = [col for col in df.columns if col not in categorical_set]
        return numeric, categorical
    categorical = [
        col for col in df.select_dtypes(include=["object", "category"]).columns
        if not is_binary_numeric(col)
    ]
    numeric = [col for col in df.columns if col not in set(categorical)]
    return numeric, list(categorical)


def _one_hot_encoder() -> OneHotEncoder:
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def _simple_imputer(strategy: str, n_jobs: int = 1):
    if strategy == "knn":
        try:
            return KNNImputer(n_neighbors=5, keep_empty_features=True)
        except TypeError:
            return KNNImputer(n_neighbors=5)
    if strategy == "mice":
        return IterativeImputer(
            initial_strategy="median",
            max_iter=10,
            random_state=42,
            keep_empty_features=True,
        )
    if strategy == "missforest":
        return IterativeImputer(
            estimator=RandomForestRegressor(
                n_estimators=100,
                max_features="sqrt",
                min_samples_leaf=2,
                n_jobs=max(1, int(n_jobs)),
                random_state=42,
            ),
            initial_strategy="median",
            max_iter=10,
            random_state=42,
            skip_complete=True,
            keep_empty_features=True,
        )
    try:
        return SimpleImputer(strategy=strategy, keep_empty_features=True)
    except TypeError:
        return SimpleImputer(strategy=strategy)


def _numeric_scaler(scale: str):
    if scale == "none":
        return None
    if scale == "standard":
        return StandardScaler()
    if scale == "minmax":
        return MinMaxScaler()
    if scale == "robust":
        return RobustScaler()
    raise ValueError(
        f"Unsupported scale='{scale}'. Use one of: none, standard, minmax, robust."
    )


def _selector_splitter(y: pd.Series, cv_splits: int, random_state: int):
    n_splits = min(int(cv_splits), int(y.value_counts().min()))
    if n_splits < 2:
        return None
    return StratifiedKFold(
        n_splits=n_splits,
        shuffle=True,
        random_state=random_state,
    )


def _selection_fingerprint(
    *,
    X: pd.DataFrame,
    y,
    task_type: str,
    cv_splits: int,
    step_fraction: float,
    min_features_to_select: int,
    max_shap_rows: int,
    max_selector_rows: int | None,
    selector_estimator_params: dict | None,
    estimator,
) -> str:
    payload = {
        "columns": list(X.columns),
        "schema_version": SHAP_RFECV_CACHE_SCHEMA_VERSION,
        "shape": list(X.shape),
        "task_type": task_type,
        "cv_splits": int(cv_splits),
        "step_fraction": float(step_fraction),
        "min_features_to_select": int(min_features_to_select),
        "max_shap_rows": int(max_shap_rows),
        "max_selector_rows": (
            None if max_selector_rows is None else int(max_selector_rows)
        ),
        "selector_estimator_params": selector_estimator_params or {},
        "estimator": estimator.__class__.__name__ if estimator is not None else None,
    }
    hasher = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8"))
    hasher.update(pd.util.hash_pandas_object(X, index=True).values.tobytes())
    hasher.update(pd.util.hash_pandas_object(pd.Series(y), index=True).values.tobytes())
    return hasher.hexdigest()[:24]


def _feature_names(X) -> List[str]:
    if isinstance(X, pd.DataFrame):
        return list(X.columns)
    if hasattr(X, "columns"):
        return list(X.columns)
    return [f"feature_{idx}" for idx in range(np.asarray(X).shape[1])]


def _as_frame(X, columns: Sequence[str]) -> pd.DataFrame:
    if isinstance(X, pd.DataFrame):
        return X
    return pd.DataFrame(np.asarray(X), columns=list(columns))
