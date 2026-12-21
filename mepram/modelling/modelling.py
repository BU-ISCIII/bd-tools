"""Full-training orchestration for legacy and benchmark-derived models."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
from importlib.metadata import PackageNotFoundError, version
from tempfile import TemporaryDirectory

import joblib
import yaml

from mepram.ml_benchmark.config import load_config
from mepram.ml_benchmark.models import get_model_registry
from mepram.ml_benchmark.runner import (
    _prepare_job_data, _resolve_existing_config_path, build_pipeline_contract,
)
from mepram.ml_benchmark.types import BenchmarkJob

import json
from fnmatch import fnmatch
import sys
from pathlib import Path
from typing import Dict, Optional, Sequence, Any, Iterable

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, KFold
from sklearn.preprocessing import LabelEncoder, MinMaxScaler, label_binarize

from .utils import (
    DELETE_COLUMNS,
    METADATA_COLUMNS,
    N_CPUS,
    JOB_ID,
    TODAY,
    TARGET_REMOVE,
    GATE_RECALL,
    compute_balanced_sample_weight,
    load_processed_dataframe,
    preprocess_train_test_features,
)
from .config import (
    data_processing_config,
    feature_view_definitions,
    modelling_feature_views,
    runtime_defaults,
)
from .models import build_binary_model, build_multiclass_model
from .optuna_utils import optimise_binary_model, optimise_multiclass_model
from .feature_filters import shap_rfecv, remove_correlated_features, fit_iqr_bounds, apply_iqr_bounds_to_nan
from .feature_selection import cap_features, _build_ranking_model
from .shap_utils import save_shap_artifacts

IQR_MULTIPLIER = float(data_processing_config().get("iqr_multiplier", 5.0))
FEATURE_PIPELINE_VERSION = "iqr_nonzero_foco_v3_catheter_cohort"


def _predictor_columns(
    columns: Sequence[str], targets: Iterable[str], metadata_columns: Sequence[str]
) -> list[str]:
    """Keep focus as a predictor while excluding IDs, dates and targets."""
    excluded = set(targets) | (set(metadata_columns) - {"foco"})
    return [column for column in columns if column not in excluded]

def _matching_columns(columns: Sequence[str], patterns: Sequence[str]) -> set[str]:
    return {
        column
        for column in columns
        if any(fnmatch(column, pattern) for pattern in patterns)
    }


def _alternative_columns(
    columns: Sequence[str], alternative: dict[str, Any]
) -> set[str]:
    selected = {
        column for column in alternative.get("include", []) if column in columns
    }
    selected |= _matching_columns(columns, alternative.get("include_patterns", []))
    return selected


def resolve_feature_view_columns(
    columns: Sequence[str],
    *,
    view_name: str,
    view_config: dict[str, Any],
) -> list[str]:
    """Resolve a named view against the columns available after preprocessing.

    The input CSV can be the baseline/full view. For each configured feature
    group, all representations are first removed and only the representation
    selected by the named view is added back. This prevents raw, binary and
    categorical duplicates from leaking into a supposedly restricted view.
    """
    available = list(columns)
    view_by_name = {
        str(view["name"]): view
        for view in view_config["feature_views"]
        if isinstance(view, dict) and "name" in view
    }

    if view_name == "all":
        return available
    if view_name not in view_by_name:
        raise ValueError(
            f"Unknown feature view '{view_name}'. Available views: "
            f"{sorted(view_by_name)} plus 'all'."
        )

    view = view_by_name[view_name]
    included = _matching_columns(available, view.get("include_patterns", ["*"]))
    included |= {c for c in view.get("include", []) if c in available}

    excluded = {
        c for c in view_config.get("baseline_exclude_columns", []) if c in available
    }
    excluded |= _matching_columns(
        available, view_config.get("baseline_exclude_patterns", [])
    )
    excluded |= {c for c in view.get("exclude", []) if c in available}
    excluded |= _matching_columns(available, view.get("exclude_patterns", []))

    groups = view_config["feature_groups"]
    for group_name, selected_alternative_name in view.get("groups", {}).items():
        if group_name not in groups:
            raise ValueError(
                f"View '{view_name}' references unknown feature group '{group_name}'."
            )
        alternatives = groups[group_name].get("alternatives", {})
        if selected_alternative_name not in alternatives:
            raise ValueError(
                f"View '{view_name}' selects unknown alternative "
                f"'{selected_alternative_name}' for group '{group_name}'."
            )

        # Remove every representation belonging to this group.
        for alternative in alternatives.values():
            excluded |= _alternative_columns(available, alternative)
            excluded |= {
                c for c in alternative.get("exclude", []) if c in available
            }
            excluded |= _matching_columns(
                available, alternative.get("exclude_patterns", [])
            )

        # Re-add only the representation selected by this view.
        selected_alternative = alternatives[selected_alternative_name]
        selected_columns = _alternative_columns(available, selected_alternative)
        included |= selected_columns
        excluded -= selected_columns

        # Explicit excludes belonging to the selected alternative still win.
        excluded |= {
            c for c in selected_alternative.get("exclude", []) if c in available
        }
        excluded |= _matching_columns(
            available, selected_alternative.get("exclude_patterns", [])
        )

    selected = [
        column for column in available
        if column in included and column not in excluded
    ]
    if not selected:
        raise ValueError(f"Feature view '{view_name}' selected no available columns.")
    return selected


def apply_feature_view(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    view_name: str,
    view_config: dict[str, Any],
    stage_name: str,
    output_dir: Optional[Path] = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    columns = resolve_feature_view_columns(
        X_train.columns,
        view_name=view_name,
        view_config=view_config,
    )
    missing_in_test = [column for column in columns if column not in X_test.columns]
    if missing_in_test:
        raise ValueError(
            f"Feature view '{view_name}' for {stage_name} has columns missing "
            f"from test data: {missing_in_test[:20]}"
        )
    print(
        f"  Feature view for {stage_name}: '{view_name}' "
        f"({len(columns)} columns before RFECV)."
    )
    if output_dir is not None:
        pd.DataFrame({"feature": columns}).to_csv(
            output_dir / f"{stage_name}_feature_view_columns.csv", index=False
        )
    return X_train.loc[:, columns].copy(), X_test.loc[:, columns].copy()


def apply_stage_correlation_filter(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    *,
    max_corr: float,
    stage_name: str,
    output_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply correlation filtering independently within a stage's feature view."""
    if max_corr >= 1.0:
        return X_train, X_test
    kept_cols = remove_correlated_features(
        X_train,
        threshold=max_corr,
        output_csv_path=output_dir / f"{stage_name}_correlation_dropped_features.csv"
    )
    removed = len(X_train.columns) - len(kept_cols)
    print(
        f"  {stage_name}: correlation filter removed {removed} columns; "
        f"{len(kept_cols)} remain."
    )
    return X_train.loc[:, kept_cols].copy(), X_test.loc[:, kept_cols].copy()


class CalibratedEnsemble:
    """Average an ensemble of models calibrated on stratified folds."""

    def __init__(self, estimators: Sequence[Any]):
        if not estimators:
            raise ValueError("At least one calibrated estimator is required.")
        self.estimators = list(estimators)
        self.classes_ = self.estimators[0].classes_

    def predict_proba(self, X):
        probabilities = [estimator.predict_proba(X) for estimator in self.estimators]
        return np.mean(probabilities, axis=0)

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]



def _make_target_aware_train_test_indices(
    targets: dict[str, pd.Series],
    *,
    test_size: float,
    random_state: int,
) -> tuple[pd.Index, pd.Index]:
    """Create one shared train/test split that preserves every target.

    A three-level cascade needs one common patient split so that Level 1,
    Level 2 and Level 3 predictions can still be connected by patient index.
    A plain ``stratify=y_sepsis`` split only preserves the Level-1 prevalence.

    Here each target contributes its class/missingness labels to a small
    iterative stratification procedure.  The resulting split is shared by all
    stages, while the CV folds used inside each model are stratified separately
    on that model's actual target via ``_make_stratified_cv``.

    Missingness is treated as a temporary stratification category. This helps
    keep target availability similar in train and test without imputing or
    changing the preprocessing pipeline. It is *not* used as a modelling
    feature or target value.
    """
    if not targets:
        raise ValueError("At least one target is required for target-aware splitting.")
    if not 0.0 < test_size < 1.0:
        raise ValueError("test_size must be strictly between 0 and 1.")

    first_target = next(iter(targets.values()))
    index = pd.Index(first_target.index)
    n_samples = len(index)
    if n_samples < 2:
        raise ValueError("At least two rows are required for train/test splitting.")

    n_test = int(round(n_samples * test_size))
    n_test = max(1, min(n_samples - 1, n_test))

    rng = np.random.default_rng(random_state)
    positions = {idx: pos for pos, idx in enumerate(index)}

    # Each row belongs to exactly one category per target. Missingness is
    # represented explicitly so that availability is balanced too.
    row_labels: list[list[tuple[str, str]]] = [[] for _ in range(n_samples)]
    label_members: dict[tuple[str, str], set[int]] = {}

    for target_name, target in targets.items():
        target = pd.Series(target, index=index)
        values = target.astype("string").fillna("__MISSING__")
        for pos, value in enumerate(values.tolist()):
            label = (str(target_name), str(value))
            row_labels[pos].append(label)
            label_members.setdefault(label, set()).add(pos)

    # Desired test count for each target/category. For categories represented
    # by only one observation, zero is requested: it is impossible to put the
    # sole observation in both train and test, so the CV safeguards below will
    # handle such rare classes explicitly.
    desired_test: dict[tuple[str, str], int] = {}
    for label, members in label_members.items():
        count = len(members)
        desired = int(round(count * test_size))
        if count >= 2 and test_size > 0 and desired == 0:
            desired = 1
        desired_test[label] = min(count, desired)

    selected_test: set[int] = set()
    remaining: set[int] = set(range(n_samples))
    selected_counts: dict[tuple[str, str], int] = {
        label: 0 for label in label_members
    }

    # Iteratively satisfy the rarest target/category requirements first.
    # A row that belongs to several currently under-filled categories gets a
    # higher score because selecting it fixes several deficits at once.
    while len(selected_test) < n_test:
        active_labels = [
            label
            for label, desired in desired_test.items()
            if desired > 0
            and desired > selected_counts[label]
            and any(pos in remaining for pos in label_members[label])
        ]
        if not active_labels:
            break

        active_labels.sort(
            key=lambda label: (
                len(label_members[label] & remaining),
                desired_test[label],
                str(label),
            )
        )
        label = active_labels[0]
        candidates = list(label_members[label] & remaining)
        if not candidates:
            continue

        def candidate_score(pos: int) -> tuple[float, float]:
            score = 0.0
            coverage = 0
            for candidate_label in row_labels[pos]:
                desired = desired_test.get(candidate_label, 0)
                if desired <= 0:
                    continue
                selected_for_label = selected_counts[candidate_label]
                deficit = max(0, desired - selected_for_label)
                if deficit:
                    score += deficit / desired
                    coverage += deficit
            return score, float(coverage)

        scores = np.asarray([candidate_score(pos)[0] for pos in candidates])
        max_score = float(scores.max())
        best = [pos for pos, score in zip(candidates, scores) if abs(float(score) - max_score) < 1e-12]
        chosen = int(rng.choice(best))
        selected_test.add(chosen)
        remaining.remove(chosen)
        for candidate_label in row_labels[chosen]:
            selected_counts[candidate_label] += 1

    # If all target/category quotas have been satisfied before reaching the
    # exact test size, fill the remaining slots randomly.
    if len(selected_test) < n_test:
        remaining_list = np.asarray(sorted(remaining), dtype=int)
        extra = rng.choice(remaining_list, size=n_test - len(selected_test), replace=False)
        selected_test.update(int(pos) for pos in extra)

    test_positions = sorted(selected_test)
    train_positions = sorted(set(range(n_samples)) - selected_test)
    train_index = index.take(train_positions)
    test_index = index.take(test_positions)

    return train_index, test_index


def _print_target_split_diagnostics(
    targets: dict[str, pd.Series],
    train_index: pd.Index,
    test_index: pd.Index,
) -> None:
    """Print train/test prevalence for every target used in the shared split."""
    print("Target-aware train/test stratification:")
    for target_name, target in targets.items():
        series = pd.Series(target)
        train = series.reindex(train_index)
        test = series.reindex(test_index)
        train_dist = train.astype("string").fillna("<MISSING>").value_counts(normalize=True).sort_index()
        test_dist = test.astype("string").fillna("<MISSING>").value_counts(normalize=True).sort_index()
        labels = sorted(set(train_dist.index) | set(test_dist.index))
        parts = []
        for label in labels:
            parts.append(
                f"{label}: {train_dist.get(label, 0.0):.3f}/{test_dist.get(label, 0.0):.3f}"
            )
        print(f"  {target_name}: " + ", ".join(parts))


def _make_stratified_cv(y: pd.Series, n_splits: int, random_state: int):
    """Build CV folds stratified on the target supplied to this model.

    This helper is deliberately called separately for Level 1 sepsis, Level 2
    gate/etiology, Level 3 gate and Level 3 resistance, rather than reusing
    the Level-1 sepsis labels for every model.
    """
    class_counts = pd.Series(y).value_counts()
    if class_counts.empty or len(class_counts) < 2:
        raise ValueError("At least two classes are required for stratified CV.")

    min_class_count = int(class_counts.min())
    # If any class has fewer than two observations, stratified folds are
    # impossible. Fall back to a non-stratified KFold with a safe number of
    # splits instead of failing hard; this keeps training going while clearly
    # warning the user about the change in CV semantics.
    if min_class_count < 2:
        import warnings

        warnings.warn(
            f"Some classes have fewer than 2 observations (min={min_class_count}); "
            "falling back to non-stratified KFold for cross-validation.",
            UserWarning,
        )
        n_samples = len(y)
        k = max(2, min(n_splits, n_samples))
        return KFold(n_splits=k, shuffle=True, random_state=random_state)

    effective_splits = min(n_splits, min_class_count)
    if effective_splits < 2:
        raise ValueError(
            "At least two observations in every class are required for stratified CV."
        )
    return StratifiedKFold(
        n_splits=effective_splits,
        shuffle=True,
        random_state=random_state,
    )


def _fit_stratified_calibrated_ensemble(
    base_estimator,
    X: pd.DataFrame,
    y: pd.Series,
    *,
    n_splits: int,
    random_state: int,
    method: str = "isotonic",
    sample_weight: Optional[pd.Series] = None,
):
    """Fit fold-specific base models and calibrate each on a disjoint stratified fold."""
    cv = _make_stratified_cv(y, n_splits, random_state)
    calibrated_estimators = []
    for fit_idx, calibration_idx in cv.split(X, y):
        estimator = clone(base_estimator)
        fit_kwargs = {}
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = np.asarray(sample_weight.iloc[fit_idx])
        estimator.fit(X.iloc[fit_idx], y.iloc[fit_idx], **fit_kwargs)
        try:
            calibrator = CalibratedClassifierCV(estimator=estimator, cv="prefit", method=method)
        except TypeError:  # sklearn < 1.2
            calibrator = CalibratedClassifierCV(base_estimator=estimator, cv="prefit", method=method)
        calibration_kwargs = {}
        if sample_weight is not None:
            calibration_kwargs["sample_weight"] = np.asarray(sample_weight.iloc[calibration_idx])
        calibrator.fit(X.iloc[calibration_idx], y.iloc[calibration_idx], **calibration_kwargs)
        calibrated_estimators.append(calibrator)
    return CalibratedEnsemble(calibrated_estimators)


def _generate_stratified_calibrated_oof_binary(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    best_params: dict,
    model_type: str,
    n_splits: int,
    random_state: int,
    sample_weight: Optional[pd.Series] = None,
    method: str = "isotonic",
) -> np.ndarray:
    """Calibrated stratified OOF probabilities for threshold selection/stacking."""
    outer_cv = _make_stratified_cv(y, n_splits, random_state)
    oof = np.full(len(X), np.nan, dtype=float)
    for fold, (train_idx, valid_idx) in enumerate(outer_cv.split(X, y)):
        X_tr, X_va = X.iloc[train_idx], X.iloc[valid_idx]
        y_tr = y.iloc[train_idx]
        sw_tr = sample_weight.iloc[train_idx] if sample_weight is not None else None
        model = _fit_stratified_calibrated_ensemble(
            build_binary_model(model_type, best_params.copy()),
            X_tr, y_tr,
            n_splits=max(2, min(n_splits - 1, int(y_tr.value_counts().min()))),
            random_state=random_state + fold + 1,
            method=method,
            sample_weight=sw_tr,
        )
        oof[valid_idx] = model.predict_proba(X_va)[:, 1]
    if np.isnan(oof).any():
        raise RuntimeError("Stratified calibrated OOF generation left missing predictions.")
    return oof



def _find_threshold_for_positive_recall(
    y_true: pd.Series,
    probabilities: np.ndarray,
    *,
    target_recall: float,
) -> float:
    """Choose the lowest threshold that reaches the requested POSITIVE recall.

    ``1`` is always the clinically/model-defined positive class.  This helper
    deliberately uses ``recall_score(..., pos_label=1)`` semantics rather than
    macro recall, so a recall target such as 0.80 means sensitivity for the
    positive class (e.g. culture-positive or cefalosporin-resistant), not for
    the negative class.
    """
    if not 0.0 <= target_recall <= 1.0:
        raise ValueError("target_recall must be between 0 and 1.")

    y_array = np.asarray(y_true, dtype=int)
    proba_array = np.asarray(probabilities, dtype=float)
    if len(y_array) != len(proba_array):
        raise ValueError("y_true and probabilities must have the same length.")
    if not np.isfinite(proba_array).all():
        raise ValueError("probabilities contain NaN or infinite values.")
    if not np.any(y_array == 1):
        raise ValueError("Positive class (1) is absent; positive recall is undefined.")

    candidate_thresholds = np.unique(
        np.concatenate(([0.0], proba_array, [1.0]))
    )

    feasible: list[tuple[float, float]] = []
    for threshold in candidate_thresholds:
        predictions = (proba_array >= threshold).astype(int)
        recall = recall_score(
            y_array, predictions, pos_label=1, zero_division=0
        )
        if recall + 1e-12 >= target_recall:
            feasible.append((float(threshold), float(recall)))

    if not feasible:
        # Threshold 0.0 predicts every row positive, so this should only occur
        # for malformed labels/probabilities; fail loudly rather than silently
        # optimizing the wrong class.
        raise ValueError(
            f"No threshold achieved positive-class recall >= {target_recall:.3f}."
        )

    # Among thresholds satisfying the requested sensitivity, choose the
    # highest threshold: this is the most conservative operating point while
    # still meeting the recall requirement.
    best_threshold = max(feasible, key=lambda item: item[0])[0]
    return best_threshold


def _find_best_macro_f1_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    """Choose a binary threshold from OOF probabilities by maximum macro F1."""
    y_array = np.asarray(y_true, dtype=int)
    proba_array = np.asarray(probabilities, dtype=float)
    candidate_thresholds = np.unique(
        np.concatenate(([0.0], proba_array, [1.0]))
    )
    best_threshold = 0.5
    best_score = -np.inf
    for threshold in candidate_thresholds:
        predictions = (proba_array >= threshold).astype(int)
        score = f1_score(y_array, predictions, average="macro", zero_division=0)
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    return best_threshold


def _find_threshold_for_specificity(
    y_true: pd.Series,
    probabilities: np.ndarray,
    *,
    target_specificity: float,
) -> float:
    """
    Select the threshold giving maximum recall while maintaining at least
    ``target_specificity`` on the supplied OOF predictions.

    This is intentionally threshold optimisation, not a change to the
    CatBoost loss. It is therefore safe to enable/disable from the CLI while
    keeping the feature/preprocessing pipeline unchanged.
    """
    if not 0.0 <= target_specificity <= 1.0:
        raise ValueError("target_specificity must be between 0 and 1.")

    y_array = np.asarray(y_true, dtype=int)
    proba_array = np.asarray(probabilities, dtype=float)
    candidate_thresholds = np.unique(
        np.concatenate(([0.0], proba_array, [1.0]))
    )

    best_threshold = 1.0
    best_recall = -np.inf
    best_specificity = -np.inf

    for threshold in candidate_thresholds:
        predictions = (proba_array >= threshold).astype(int)
        negatives = y_array == 0
        positive = y_array == 1
        tn = int(np.sum(negatives & (predictions == 0)))
        fp = int(np.sum(negatives & (predictions == 1)))
        fn = int(np.sum(positive & (predictions == 0)))
        tp = int(np.sum(positive & (predictions == 1)))

        specificity = tn / (tn + fp) if (tn + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0

        if specificity + 1e-12 >= target_specificity:
            if (recall > best_recall + 1e-12) or (
                abs(recall - best_recall) <= 1e-12
                and specificity > best_specificity + 1e-12
            ):
                best_threshold = float(threshold)
                best_recall = float(recall)
                best_specificity = float(specificity)

    if best_recall == -np.inf:
        raise ValueError(
            f"No OOF threshold achieved the requested specificity "
            f"of {target_specificity:.3f}."
        )

    return best_threshold


def _select_binary_threshold(
    y_true: pd.Series,
    probabilities: np.ndarray,
    *,
    recall_at_specificity: Optional[float] = None,
) -> tuple[float, str]:
    """Select the binary threshold according to the requested strategy."""
    if recall_at_specificity is not None:
        threshold = _find_threshold_for_specificity(
            y_true,
            probabilities,
            target_specificity=recall_at_specificity,
        )
        return threshold, f"max_recall_at_specificity_{recall_at_specificity:.3f}"

    return _find_best_macro_f1_threshold(y_true, probabilities), "best_macro_f1"


def _get_target_recall(args, specific_attr: str) -> Optional[float]:
    """Return the recall target for one prediction level.

    Per-level settings take precedence. The legacy global --optimize-recall /
    --min-recall pair remains a fallback for backwards compatibility.
    """
    value = getattr(args, specific_attr, None)
    if value is None and bool(getattr(args, "optimize_recall", False)):
        value = getattr(args, "min_recall", None)
        if value is None:
            value = 0.80
    if value is None:
        return None
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{specific_attr} must be between 0 and 1.")
    return value

def _map_hemo_subtype_to_gnb_binary(target_series: pd.Series) -> pd.Series:
    return pd.Series(
        np.where(target_series.str.contains("GNB", case=False, na=False), "GNB", "non_GNB"),
        index=target_series.index,
        name=target_series.name,
    )

def _encode_gnb_binary(target_series: pd.Series) -> pd.Series:
    return pd.Series(
        np.where(target_series.str.contains("GNB", case=False, na=False), 1, 0),
        index=target_series.index,
        name=target_series.name,
    )

def _build_focus_mask(foco_series: pd.Series, allowed_focos: List[str]) -> pd.Series:
    if not allowed_focos:
        return pd.Series(True, index=foco_series.index)
    allowed = {str(value).strip().casefold() for value in allowed_focos if str(value).strip()}
    if not allowed:
        return pd.Series(True, index=foco_series.index)
    normalized = foco_series.astype("string").fillna("").str.casefold()
    return normalized.isin(allowed)

def run_training(args: argparse.Namespace) -> None:
    """Single entry point for legacy, benchmark endpoint, staged and refit training."""
    if getattr(args, "benchmark_runs", None):
        if not getattr(args, "benchmark_training", False):
            return train_from_benchmark_manifest(
                args.benchmark_runs, args.output_dir,
                stages=getattr(args, "benchmark_stage", None) or None,
            )
        if getattr(args, "benchmark_gate_stage", None):
            return train_benchmark_staged(args)
        manifest = yaml.safe_load(Path(args.benchmark_runs).read_text())
        run = manifest["runs"][args.benchmark_stage[0]]
        if run["target"] != "sepsis":
            return train_benchmark_endpoint(args)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    print("SELECTED ARGS:", args)
    skip_shap_values = getattr(args, "skip_shap_values", False)
    recall_at_specificity = getattr(args, "optimize_recall_at_specificity", None)
    run_optimize_recall = bool(getattr(args, "optimize_recall", False))
    run_min_recall = getattr(args, "min_recall", None)
    recall_targets = {
        "level1": _get_target_recall(args, "l1_min_recall"),
        "level2_gate": _get_target_recall(args, "l2_gate_min_recall"),
        "level2_etiology": _get_target_recall(args, "l2_etiology_min_recall"),
        "level3_gate": _get_target_recall(args, "l3_gate_min_recall"),
        "level3_cef": _get_target_recall(args, "l3_cef_min_recall"),
    }
    print("Target-specific positive-class recall thresholds:")
    for level_name, target in recall_targets.items():
        print(f"  {level_name}: {target if target is not None else 'disabled'}")
    # Validate recall-related CLI flags to avoid redundant/conflicting usage.
    if getattr(args, "optimize_recall", False):
        per_level_flags = [
            getattr(args, "l1_min_recall", None),
            getattr(args, "l2_gate_min_recall", None),
            getattr(args, "l2_etiology_min_recall", None),
            getattr(args, "l3_gate_min_recall", None),
            getattr(args, "l3_cef_min_recall", None),
        ]
        if any(flag is not None for flag in per_level_flags):
            print(
                "WARNING: per-level --*-min-recall settings detected; they will "
                "take precedence over --optimize-recall for those levels.",
                file=sys.stderr,
            )
    if recall_at_specificity is not None:
        if not 0.0 <= recall_at_specificity <= 1.0:
            raise ValueError("--optimize-recall-at-specificity must be between 0 and 1.")
        print(
            f"Recall optimisation enabled: maximise recall subject to "
            f"specificity >= {recall_at_specificity:.3f}."
        )
    else:
        print("Recall-at-specificity optimisation disabled; using existing threshold strategy.")

    feature_view_config = feature_view_definitions()
    stage_feature_views = dict(modelling_feature_views())

    print("Feature views selected for modelling:")
    for stage, view_name in stage_feature_views.items():
        print(f"  {stage}: {view_name}")

    defined_views = {
        str(view["name"])
        for view in feature_view_config["feature_views"]
        if isinstance(view, dict) and "name" in view
    }

    unknown_assignments = {
        stage: view_name
        for stage, view_name in stage_feature_views.items()
        if view_name != "all" and view_name not in defined_views
    }

    if unknown_assignments:
        raise ValueError(
            "The modelling configuration references undefined feature views: "
            f"{unknown_assignments}. Available views: "
            f"{sorted(defined_views | {'all'})}"
        )
    print("STAGE FEATURE VIEWS:", stage_feature_views)

    # ------------------------------------------------------------------
    # 1. Load & preprocess
    # ------------------------------------------------------------------
    all_targets = {
        args.sepsis_target,
        args.etiology_target,
        args.etiology_gate_target,
        args.resistance_gate_target,
        args.cef_target,
        args.weight_column,
    }
    cols_to_delete = list(DELETE_COLUMNS)
    cols_to_delete.extend([x for x in TARGET_REMOVE if x not in all_targets])

    df = load_processed_dataframe(args.database_file, cols_to_delete)

    missing = [c for c in all_targets if c not in df.columns]
    if missing:
        raise ValueError(f"Required columns missing from dataframe: {missing}")

    working_df = df.copy()
    working_df[args.weight_column] = pd.to_numeric(
        working_df[args.weight_column], errors="coerce"
    )
    # Drop rows where sepsis label or weight is missing (needed for split stratification)
    working_df = working_df.dropna(subset=[args.sepsis_target, args.weight_column])
    working_df = working_df[working_df[args.weight_column] > 0]

    available_metadata_cols = [c for c in METADATA_COLUMNS if c in working_df.columns]
    if "foco" in working_df.columns and "foco" not in available_metadata_cols:
        available_metadata_cols.append("foco")
    metadata_df = working_df[available_metadata_cols].copy()

    # Focus remains in metadata for stage masks/reports, but is also available
    # to every model as a train-fitted one-hot encoded predictor.
    feature_cols = _predictor_columns(
        working_df.columns, all_targets, available_metadata_cols
    )
    if not feature_cols:
        raise ValueError("No feature columns remain after excluding targets.")

    feature_df_raw = working_df[feature_cols]
    benchmark_context = None
    if getattr(args, "benchmark_training", False):
        benchmark_context = prepare_benchmark_training(args, working_df.index)
        feature_df_raw = benchmark_context[3]
        stage_feature_views["level1_sepsis"] = benchmark_context[1].feature_view.name

    # ------------------------------------------------------------------
    # 2. One-row-per-patient validation and stratified train/test split
    # ------------------------------------------------------------------
    if "person_id" not in working_df.columns:
        raise ValueError("person_id is required to verify one row per patient.")

    duplicated_mask = working_df["person_id"].duplicated(keep=False)
    if duplicated_mask.any():
        duplicated_patients = working_df.loc[duplicated_mask, "person_id"].nunique()
        duplicated_rows = int(duplicated_mask.sum())
        raise ValueError(
            "Expected exactly one row per patient, but found "
            f"{duplicated_patients} duplicated person_id values across "
            f"{duplicated_rows} rows."
        )
    print(
        f"Confirmed one row per patient: {working_df['person_id'].nunique()} "
        f"unique patients across {len(working_df)} rows."
    )

    y_sepsis = working_df.loc[feature_df_raw.index, args.sepsis_target]
    y_hemo = working_df.loc[feature_df_raw.index, args.etiology_target]
    y_hemo_gate = working_df.loc[feature_df_raw.index, args.etiology_gate_target]
    y_resistance_gate = working_df.loc[feature_df_raw.index, args.resistance_gate_target]
    y_cef = working_df.loc[feature_df_raw.index, args.cef_target]
    w = working_df.loc[feature_df_raw.index, args.weight_column]
    foco = working_df.loc[feature_df_raw.index, "foco"] if "foco" in working_df.columns else pd.Series(index=feature_df_raw.index, dtype="object")

    # One shared patient split is required by the three-level cascade. Rather
    # than stratifying only on sepsis, preserve the class/missingness
    # distribution of every modelling target in the common split. Each model
    # then gets its own target-specific StratifiedKFold inside this split.
    split_targets = {
        args.sepsis_target: y_sepsis,
        args.etiology_target: y_hemo,
        args.etiology_gate_target: y_hemo_gate,
        args.resistance_gate_target: y_resistance_gate,
        args.cef_target: y_cef,
    }
    train_index, test_index = _make_target_aware_train_test_indices(
        split_targets,
        test_size=args.test_size,
        random_state=args.random_state,
    )
    _print_target_split_diagnostics(split_targets, train_index, test_index)

    X_train = feature_df_raw.loc[train_index].copy()
    X_test = feature_df_raw.loc[test_index].copy()
    y_sep_train, y_sep_test = y_sepsis.loc[train_index], y_sepsis.loc[test_index]
    y_hemo_train, y_hemo_test = y_hemo.loc[train_index], y_hemo.loc[test_index]
    y_hemo_gate_train, y_hemo_gate_test = y_hemo_gate.loc[train_index], y_hemo_gate.loc[test_index]
    y_resistance_gate_train, y_resistance_gate_test = y_resistance_gate.loc[train_index], y_resistance_gate.loc[test_index]
    y_cef_train, y_cef_test = y_cef.loc[train_index], y_cef.loc[test_index]
    w_train, w_test = w.loc[train_index], w.loc[test_index]
    foco_train, foco_test = foco.loc[train_index], foco.loc[test_index]

    # ------------------------------------------------------------------
    # 2a. Leakage-safe preprocessing (fit on train, apply on test)
    # ------------------------------------------------------------------
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create processing folder for data processing artifacts
    processing_dir = output_dir / "processing"
    processing_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"person_id": working_df["person_id"],
                  "split": np.where(working_df.index.isin(train_index), "train", "test")}).to_csv(
        processing_dir / "patient_split.csv", index_label="row_index")

    if benchmark_context is None:
        iqr_bounds = fit_iqr_bounds(X_train, iqr_multiplier=IQR_MULTIPLIER)

        X_train = apply_iqr_bounds_to_nan(
            X_train,
            iqr_bounds,
            output_csv_path=output_dir / "processing" / "iqr_outliers_train.csv",
        )

        X_test = apply_iqr_bounds_to_nan(
            X_test,
            iqr_bounds,
            output_csv_path=output_dir / "processing" / "iqr_outliers_test.csv",
        )

        cat_cols = runtime_defaults().get("categorical_for_dummies", ["foco", "ultimo_antib"])
        X_train, X_test = preprocess_train_test_features(
            X_train, X_test,
            na_perc_limit=args.na_perc_limit,
            impute_missing=args.impute_missing,
            categorical_for_dummies=cat_cols,
            output_csv_paths={
                "nan_dropped": output_dir / "processing" / "nan_dropped_features.csv",
                "imputed": output_dir / "processing" / "imputed_features.csv",
            },
        )
    # Align targets/weights after row filtering caused by no-impute mode
    y_sep_train, y_hemo_train, y_hemo_gate_train, y_resistance_gate_train, y_cef_train, w_train = (
        y_sep_train.loc[X_train.index],
        y_hemo_train.loc[X_train.index],
        y_hemo_gate_train.loc[X_train.index],
        y_resistance_gate_train.loc[X_train.index],
        y_cef_train.loc[X_train.index],
        w_train.loc[X_train.index],
    )
    y_sep_test, y_hemo_test, y_hemo_gate_test, y_resistance_gate_test, y_cef_test, w_test = (
        y_sep_test.loc[X_test.index],
        y_hemo_test.loc[X_test.index],
        y_hemo_gate_test.loc[X_test.index],
        y_resistance_gate_test.loc[X_test.index],
        y_cef_test.loc[X_test.index],
        w_test.loc[X_test.index],
    )
    foco_train = foco_train.loc[X_train.index]
    foco_test = foco_test.loc[X_test.index]
    print(f"Train: {len(X_train)} rows  |  Test: {len(X_test)} rows")

    # ------------------------------------------------------------------
    # 2b. Correlation filtering is stage-specific
    # ------------------------------------------------------------------
    # Each stage may use a different feature view. Correlation filtering is
    # therefore applied after selecting that stage's view, not globally here.


    # ------------------------------------------------------------------
    # 3. Output directory
    # ------------------------------------------------------------------

    all_summaries: Dict = {
        "args": {str(k): str(v) for k, v in args.__dict__.items()},
        "feature_views": stage_feature_views,
    }
    optuna_storage = args.optuna_storage or None
    study_prefix = args.optuna_study_prefix.strip() if args.optuna_study_prefix else "three_level"
    if optuna_storage:
        print(f"Optuna storage: {optuna_storage}")

    def _study_name(tag: str) -> str:
        # Do not reuse trials tuned on older predictors or the former catheter cohort.
        return f"{study_prefix}_{tag}_{FEATURE_PIPELINE_VERSION}_rs{args.random_state}"
    
    def _format_report_with_confusion(
        *,
        title: str,
        report_label: str,
        report: str,
        confusion,
        predicted_counts: dict,
        actual_counts: dict,
        binary_labels: Optional[tuple] = None,
    ) -> str:
        text = (
            f"{title}\n\n"
            f"{report_label} classification report:\n"
            f"{report}\n"
        )

        if binary_labels is not None:
            neg, pos = binary_labels
            text += "\nConfusion matrix [TN, FP; FN, TP]:\n"
            text += f"{confusion}\n"
            text += f"predicted_true: {predicted_counts.get(pos, 0)}\n"
            text += f"predicted_false: {predicted_counts.get(neg, 0)}\n"
            text += f"real_true: {actual_counts.get(pos, 0)}\n"
            text += f"real_false: {actual_counts.get(neg, 0)}\n"
        else:
            text += "\nConfusion matrix:\n"
            text += f"{confusion}\n"
            text += f"predicted_counts: {predicted_counts}\n"
            text += f"actual_counts: {actual_counts}\n"

        return text


    class _NoOptunaStudy:
        def trials_dataframe(self):
            return pd.DataFrame()

    def _optimise_binary(*, X, y, n_splits, n_trials, random_state, sample_weight, model_type, study_name):
        if not args.skip_optuna:
            return optimise_binary_model(
                X, y, n_splits=n_splits, n_trials=n_trials, random_state=random_state,
                sample_weight=sample_weight, model_type=model_type, study_name=study_name,
                optuna_storage=optuna_storage, optuna_load_if_exists=args.optuna_load_if_exists,
            )
        return {}, 0.5, _NoOptunaStudy()

    def _optimise_multiclass(*, X, y, n_splits, n_trials, random_state, sample_weight, model_type, num_classes, study_name):
        if not args.skip_optuna:
            return optimise_multiclass_model(
                X, y, n_splits=n_splits, n_trials=n_trials, random_state=random_state,
                sample_weight=sample_weight, model_type=model_type, num_classes=num_classes,
                study_name=study_name, optuna_storage=optuna_storage,
                optuna_load_if_exists=args.optuna_load_if_exists,
            )
        return {}, _NoOptunaStudy()


    # ==================================================================
    # LEVEL 1 â€“ sepsis
    # ==================================================================
    if args.skip_level1:
        print("\n" + "=" * 60)
        print("LEVEL 1: sepsis")
        print("=" * 60)
        print("  Skipped Level 1 by flag.")
        l1_rfecv_history = {}
        all_summaries["level1_sepsis"] = {"skipped": True}
    else:
        print("\n" + "=" * 60)
        print("LEVEL 1: sepsis")
        print("=" * 60)
        l1_dir = output_dir / "level1_sepsis"
        l1_dir.mkdir(exist_ok=True)

        if benchmark_context is None:
            X1_train_base, X1_test_base = apply_feature_view(
                X_train, X_test,
                view_name=stage_feature_views["level1_sepsis"],
                view_config=feature_view_config,
                stage_name="level1_sepsis",
                output_dir=processing_dir,
            )
            X1_train_base, X1_test_base = apply_stage_correlation_filter(
                X1_train_base, X1_test_base,
                max_corr=args.max_corr,
                stage_name="level1_sepsis",
                output_dir=processing_dir,
            )

        le_sep = LabelEncoder()
        y_sep_train_enc = pd.Series(
            le_sep.fit_transform(y_sep_train.astype(str)),
            index=y_sep_train.index,
            name="sepsis_enc",
        )
        y_sep_test_enc = pd.Series(
            le_sep.transform(y_sep_test.astype(str)),
            index=y_sep_test.index,
            name="sepsis_enc",
        )

        if benchmark_context is not None:
            X_l1_train, X_l1_test = X_train, X_test
            l1_model, l1_params, l1_calibrated_oof, l1_study = fit_benchmark_level1(
                args, benchmark_context, X_l1_train, y_sep_train_enc, w_train, l1_dir,
            )
            l1_study = l1_study if l1_study is not None else _NoOptunaStudy()
            l1_features = list(l1_model[:-1].get_feature_names_out())
            selected_features = l1_features
            l1_rfecv_history = {}
            l1_optuna_threshold = 0.5
        else:
            sw_l1 = compute_balanced_sample_weight(y_sep_train_enc, w_train)

            rank_model_l1 = _build_ranking_model(args.model_type, y_sep_train_enc, args.random_state)
            if args.skip_rfecv:
                print("  Skipping RFECV for Level 1 â€“ using all features.")
                selected_features = X1_train_base.columns.tolist()
                l1_rfecv_history = {}
            else:
                print("  Selecting Level 1 features by SHAP importance â€¦")
                selected_features, l1_rfecv_history = shap_rfecv(
                    rank_model_l1, X1_train_base, y_sep_train_enc, min_features=1, max_features=args.max_features, scoring="pr_auc",
                    output_csv_path=output_dir / "processing" / "l1_rfecv_features.csv",
                )
            l1_features = cap_features(
                selected_features, X1_train_base, y_sep_train_enc,
                args.max_features, args.random_state, args.model_type, rank_model=rank_model_l1
            )
            print(f"  SHAP selection kept {len(l1_features)} features.")

            scaler_l1 = MinMaxScaler()
            X_l1_train = pd.DataFrame(
                scaler_l1.fit_transform(X1_train_base[l1_features]),
                columns=l1_features, index=X_train.index,
            )
            X_l1_test = pd.DataFrame(
                scaler_l1.transform(X1_test_base[l1_features]),
                columns=l1_features, index=X_test.index,
            )

            print("  Optimising Level 1 model â€¦")
            l1_params, l1_threshold, l1_study = _optimise_binary(
                X=X_l1_train, y=y_sep_train_enc,
                n_splits=args.cv_splits,
                n_trials=args.binary_trials,
                random_state=args.random_state,
                sample_weight=sw_l1,
                model_type=args.model_type,
                study_name=_study_name("l1")
            )
            l1_optuna_threshold = l1_threshold
            l1_calibrated_oof = _generate_stratified_calibrated_oof_binary(
                X=X_l1_train,
                y=y_sep_train_enc,
                best_params=l1_params,
                model_type=args.model_type,
                n_splits=args.cv_splits,
                random_state=args.random_state,
                sample_weight=sw_l1,
                method="isotonic",
            )
        l1_recall_target = recall_targets["level1"]
        if l1_recall_target is not None:
            l1_threshold = _find_threshold_for_positive_recall(
                y_sep_train_enc, l1_calibrated_oof, target_recall=l1_recall_target
            )
            l1_threshold_strategy = f"positive_recall_{l1_recall_target:.3f}"
        else:
            l1_threshold, l1_threshold_strategy = _select_binary_threshold(
                y_sep_train_enc, l1_calibrated_oof,
                recall_at_specificity=recall_at_specificity,
            )
        print(
            f"  Optuna threshold: {l1_optuna_threshold:.3f}  |  "
            f"OOF threshold: {l1_threshold:.3f}"
        )

        # Final Level 1 model trained on all training data, then calibrated
        if benchmark_context is None:
            l1_base = build_binary_model(args.model_type, l1_params.copy())
            l1_model = _fit_stratified_calibrated_ensemble(
                l1_base, X_l1_train, y_sep_train_enc,
                n_splits=min(5, args.cv_splits), random_state=args.random_state,
                method="isotonic", sample_weight=sw_l1,
            )
            from .result_artifacts import export_legacy_estimator
            export_legacy_estimator(l1_model, X_l1_train, l1_dir)

        l1_test_proba = l1_model.predict_proba(X_l1_test)[:, 1]
        l1_test_pred = (l1_test_proba >= l1_threshold).astype(int)

        l1_report = classification_report(
            y_sep_test_enc, l1_test_pred,
            target_names=[str(c) for c in le_sep.classes_],
            zero_division=0,
        )
        l1_auc = roc_auc_score(y_sep_test_enc, l1_test_proba)
        l1_pr_auc = average_precision_score(y_sep_test_enc, l1_test_proba)
        l1_f1 = f1_score(y_sep_test_enc, l1_test_pred, average="macro", zero_division=0)
        l1_precision = precision_score(y_sep_test_enc, l1_test_pred, average="macro", zero_division=0)
        l1_recall = recall_score(y_sep_test_enc, l1_test_pred, average="macro", zero_division=0)
        print(
            f"  Level 1 â€“ Macro F1: {l1_f1:.3f}  |  ROC-AUC: {l1_auc:.3f}  |  PR-AUC: {l1_pr_auc:.3f}"
            f"  |  Precision: {l1_precision:.3f}  |  Recall: {l1_recall:.3f}"
        )

        l1_confusion = confusion_matrix(y_sep_test_enc, l1_test_pred, labels=[0, 1]).tolist()
        l1_pred_counts = pd.Series(l1_test_pred).map({0: le_sep.classes_[0], 1: le_sep.classes_[1]}).value_counts().to_dict()
        l1_true_counts = pd.Series(y_sep_test_enc).map({0: le_sep.classes_[0], 1: le_sep.classes_[1]}).value_counts().to_dict()
        l1_report_text = (
            "Level 1 Sepsis Report\n\n"
            + l1_report
            + "\nConfusion matrix [TN, FP; FN, TP]:\n"
            + f"{l1_confusion}\n"
            + f"predicted_counts: {l1_pred_counts}\n"
            + f"actual_counts: {l1_true_counts}\n"
        )

        # Level 1
        (l1_dir / f"report_{args.sepsis_target}.txt").write_text(l1_report_text)
        (l1_dir / "summary.json").write_text(json.dumps({
            "target": args.sepsis_target,
            "params": l1_params,
            "threshold": l1_threshold,
            "macro_f1": l1_f1,
            "roc_auc": l1_auc,
            "pr_auc": l1_pr_auc,
            "precision": l1_precision,
            "recall": l1_recall,
            "classes": le_sep.classes_.tolist(),
            "negative_label": str(le_sep.classes_[0]),
            "positive_label": str(le_sep.classes_[1]),
            "predicted_counts": l1_pred_counts,
            "actual_counts": l1_true_counts,
            "confusion_matrix": l1_confusion,
            "shaprfecv_features": selected_features,
            "features": l1_features,
        }, indent=2))
        if benchmark_context is not None:
            from .prediction_models import export_prediction_model
            export_prediction_model(l1_dir, l1_model)
        from .result_artifacts import prepare_run_artifacts
        prepare_run_artifacts(output_dir)
        l1_study.trials_dataframe().to_csv(l1_dir / "optuna_trials.csv", index=False)
        l1_pred_df = pd.DataFrame({
            "true": y_sep_test_enc.values,
            "pred": l1_test_pred,
            "proba": l1_test_proba,
        }, index=X_l1_test.index)

        l1_pred_df = metadata_df.reindex(l1_pred_df.index).join(l1_pred_df)

        # Add human-readable labels and error/margin info (like stage-1 gate)
        l1_pred_df["true_label"] = np.where(l1_pred_df["true"] == 1, str(le_sep.classes_[1]), str(le_sep.classes_[0]))
        l1_pred_df["pred_label"] = np.where(l1_pred_df["pred"] == 1, str(le_sep.classes_[1]), str(le_sep.classes_[0]))

        l1_pred_df["error_type"] = np.select(
            [
                (l1_pred_df["true"] == 0) & (l1_pred_df["pred"] == 0),
                (l1_pred_df["true"] == 0) & (l1_pred_df["pred"] == 1),
                (l1_pred_df["true"] == 1) & (l1_pred_df["pred"] == 0),
                (l1_pred_df["true"] == 1) & (l1_pred_df["pred"] == 1),
            ],
            ["TN", "FP", "FN", "TP"],
            default="NA",
        )

        l1_pred_df["margin_from_threshold"] = l1_pred_df["proba"] - float(l1_threshold)
        l1_pred_df["abs_margin_from_threshold"] = l1_pred_df["margin_from_threshold"].abs()

        l1_pred_df.to_csv(l1_dir / "predictions.csv", index_label="row_index")

        # Predictions CSV contains labels, probabilities and margin fields

        all_summaries["level1_sepsis"] = {
            "target": args.sepsis_target,
            "macro_f1": l1_f1,
            "roc_auc": l1_auc,
            "pr_auc": l1_pr_auc,
            "precision": l1_precision,
            "recall": l1_recall,
            "classes": le_sep.classes_.tolist(),
            "negative_label": str(le_sep.classes_[0]),
            "positive_label": str(le_sep.classes_[1]),
            "threshold": l1_threshold,
            "threshold_strategy": l1_threshold_strategy,
            "positive_recall_target": recall_targets["level1"],
            "predicted_counts": l1_pred_counts,
            "actual_counts": l1_true_counts,
            "confusion_matrix": l1_confusion,
        }

        # save SHAP values for level 1 sepsis model if not skipped
        if not skip_shap_values:
            shap_model, shap_train, shap_test, shap_features = l1_model, X_l1_train, X_l1_test, l1_features
            if benchmark_context is not None:
                shap_model, shap_train, shap_test, shap_features = benchmark_shap_inputs(
                    l1_model, X_l1_train, X_l1_test)
            save_shap_artifacts(
                model=shap_model,
                X_train=shap_train,
                X_test=shap_test,
                feature_names=shap_features,
                explain_size=len(X_l1_test),
                output_dir=l1_dir / "shap",
                stage_name="level1_sepsis",
                class_names=[str(c) for c in le_sep.classes_],
                random_state=args.random_state,
            )

    # ==================================================================
    # LEVEL 2 â€“ two-stage binary hemo model
    # ==================================================================
    if args.skip_level2:
        print("\n" + "=" * 60)
        print("LEVEL 2: skipped")
        print("=" * 60)
        print("  Skipped Level 2 by flag.")
        l2_rfecv_history = {}
        all_summaries["level2_etiology"] = {"skipped": True}
    else:
        print("\n" + "=" * 60)
        print(
            "LEVEL 2: "
            + ("direct hemo etiology" if args.skip_l2_gate else "two-stage hemo (positive gate -> subtype)")
        )
        print("=" * 60)
        l2_dir = output_dir / "level2_etiology"
        l2_dir.mkdir(exist_ok=True)
        l2_focus_train_mask = _build_focus_mask(foco_train, args.level2_focus)
        l2_focus_test_mask = _build_focus_mask(foco_test, args.level2_focus)
        if args.level2_focus:
            print(
                "  Level 2 pre-gate/direct foco hard filter: "
                f"{args.level2_focus}"
            )
            print(
                "  Rows retained by foco filter â€“ "
                f"train: {int(l2_focus_train_mask.sum())}/{len(l2_focus_train_mask)}"
                f"  |  test: {int(l2_focus_test_mask.sum())}/{len(l2_focus_test_mask)}"
            )

        hemo_valid_train = y_hemo_train.notna() & l2_focus_train_mask
        hemo_valid_test = y_hemo_test.notna() & l2_focus_test_mask
        if not hemo_valid_train.any():
            raise ValueError(
                "No non-null hemo labels remain in train for Level 2 after foco filtering."
            )

        if args.skip_l2_gate:
            # Direct etiology prediction including NEGATIVE as a class.
            X2_direct_train_view, X2_direct_test_view = apply_feature_view(
                X_train, X_test,
                view_name=stage_feature_views["level2_etiology"],
                view_config=feature_view_config,
                stage_name="level2_direct_etiology",
                output_dir=processing_dir,
            )
            X2_train_base = X2_direct_train_view.loc[hemo_valid_train].copy()
            X2_test_base = X2_direct_test_view.loc[hemo_valid_test].copy()
            X2_train_base, X2_test_base = apply_stage_correlation_filter(
                X2_train_base, X2_test_base,
                max_corr=args.max_corr,
                stage_name="level2_direct_etiology",
                output_dir=processing_dir,
            )
            y2_train_raw = y_hemo_train.loc[hemo_valid_train].astype(str)
            y2_test_raw = y_hemo_test.loc[hemo_valid_test].astype(str)

            # Direct etiology uses the same target-mode semantics as gated
            # Stage 2:
            #   binary     -> GNB vs non_GNB
            #   multiclass -> original etiology classes
            #   auto       -> keep original classes; use binary estimator only
            #                 when exactly two classes are present
            direct_mode = args.etiology_stage2_mode
            if direct_mode == "binary":
                print("  Direct etiology mode: binary GNB vs non-GNB")
                y2_train_raw = _map_hemo_subtype_to_gnb_binary(y2_train_raw)
                y2_test_raw = _map_hemo_subtype_to_gnb_binary(y2_test_raw)
            elif direct_mode == "multiclass":
                print("  Direct etiology mode: multiclass (all etiology classes)")
            elif direct_mode == "auto":
                print("  Direct etiology mode: auto (binary if 2 classes else multiclass)")
            else:
                raise ValueError(
                    "Unknown etiology stage-2 mode "
                    f"{direct_mode!r}; expected 'auto', 'binary', or 'multiclass'."
                )

            if direct_mode == "binary" and y2_train_raw.nunique() < 2:
                raise ValueError(
                    "Direct Level 2 binary mode requires both GNB and non_GNB "
                    "labels in the training subset."
                )

            if direct_mode == "binary":
                label_map = {"non_GNB": 0, "GNB": 1}
                y2_train = pd.Series(
                    y2_train_raw.map(label_map).astype(int),
                    index=y2_train_raw.index,
                    name="hemo_enc",
                )

                test_mask = y2_test_raw.isin(label_map)
                X2_test_base = X2_test_base.loc[test_mask].copy()
                y2_test_raw = y2_test_raw.loc[test_mask]
                y2_test = pd.Series(
                    y2_test_raw.map(label_map).astype(int),
                    index=y2_test_raw.index,
                    name="hemo_enc",
                )

                if X2_test_base.empty:
                    raise ValueError(
                        "No test rows remain for Level 2 direct etiology after filtering to labels seen in training."
                    )

                l2_target_names = ["non_GNB", "GNB"]
                is_binary_subtype = True
            else:
                le_l2 = LabelEncoder()
                y2_train = pd.Series(
                    le_l2.fit_transform(y2_train_raw),
                    index=y2_train_raw.index,
                    name="hemo_enc",
                )

                test_mask = y2_test_raw.isin(le_l2.classes_)
                X2_test_base = X2_test_base.loc[test_mask].copy()
                y2_test_raw = y2_test_raw.loc[test_mask]
                y2_test = pd.Series(
                    le_l2.transform(y2_test_raw),
                    index=y2_test_raw.index,
                    name="hemo_enc",
                )

                if X2_test_base.empty:
                    raise ValueError(
                        "No test rows remain for Level 2 direct etiology after filtering to labels seen in training."
                    )

                l2_target_names = [str(c) for c in le_l2.classes_]
                is_binary_subtype = len(le_l2.classes_) == 2

            print(f"  Direct hemo etiology classes: {l2_target_names}")
            print(f"  Train rows: {len(X2_train_base)}  |  test rows: {len(X2_test_base)}")

            rank_model_l2 = _build_ranking_model(args.model_type, y2_train, args.random_state)
            if args.skip_rfecv:
                print("  Skipping RFECV for Level 2 direct etiology â€“ using all features.")
                l2_shap_feats = X2_train_base.columns.tolist()
                l2_rfecv_history = {}
            else:
                print("  Selecting Level 2 direct etiology features by SHAP importance â€¦")
                l2_shap_feats, l2_rfecv_history = shap_rfecv(
                    rank_model_l2, X2_train_base, y2_train, min_features=1, max_features=args.max_features, scoring="pr_auc",
                    output_csv_path=output_dir / "processing" / "l2_direct_rfecv_features.csv",
                )
            l2_features = cap_features(
                l2_shap_feats, X2_train_base, y2_train,
                args.max_features, args.random_state, args.model_type, rank_model=rank_model_l2
            )
            print(f"  Direct Level 2 SHAP selection kept {len(l2_features)} features.")

            scaler_l2 = MinMaxScaler()
            X2_train_scaled = pd.DataFrame(
                scaler_l2.fit_transform(X2_train_base[l2_features]),
                columns=l2_features, index=X2_train_base.index,
            )
            X2_test_scaled = pd.DataFrame(
                scaler_l2.transform(X2_test_base[l2_features]),
                columns=l2_features, index=X2_test_base.index,
            )

            sw_l2 = compute_balanced_sample_weight(y2_train, w_train.reindex(y2_train.index))
            print("  Optimising Level 2 direct etiology model â€¦")
            if is_binary_subtype:
                l2_params, l2_threshold, l2_study = _optimise_binary(
                    X=X2_train_scaled, y=y2_train,
                    n_splits=args.cv_splits,
                    n_trials=args.binary_trials,
                    random_state=args.random_state,
                    sample_weight=sw_l2,
                    model_type=args.model_type,
                    study_name=_study_name("l2_direct_bin")
                )
                l2_optuna_threshold = l2_threshold
                l2_calibrated_oof = _generate_stratified_calibrated_oof_binary(
                    X=X2_train_scaled,
                    y=y2_train,
                    best_params=l2_params,
                    model_type=args.model_type,
                    n_splits=args.cv_splits,
                    random_state=args.random_state,
                    sample_weight=sw_l2,
                    method="isotonic",
                )
                l2_recall_target = recall_targets["level2_etiology"]
                if l2_recall_target is not None:
                    l2_threshold = _find_threshold_for_positive_recall(
                        y2_train, l2_calibrated_oof, target_recall=l2_recall_target
                    )
                    l2_threshold_strategy = f"positive_recall_{l2_recall_target:.3f}"
                else:
                    l2_threshold, l2_threshold_strategy = _select_binary_threshold(
                        y2_train, l2_calibrated_oof,
                        recall_at_specificity=recall_at_specificity,
                    )
                l2_base = build_binary_model(args.model_type, l2_params.copy())
            else:
                l2_params, l2_study = _optimise_multiclass(
                    X=X2_train_scaled, y=y2_train,
                    n_splits=args.cv_splits,
                    n_trials=args.binary_trials,
                    random_state=args.random_state,
                    sample_weight=sw_l2,
                    model_type=args.model_type,
                    num_classes=len(le_l2.classes_),
                    study_name=_study_name("l2_direct_multi")
                )
                l2_threshold = None
                l2_base = build_multiclass_model(args.model_type, l2_params.copy(), len(le_l2.classes_))

            l2_model = _fit_stratified_calibrated_ensemble(
                l2_base, X2_train_scaled, y2_train,
                n_splits=min(5, args.cv_splits), random_state=args.random_state,
                method="isotonic", sample_weight=sw_l2,
            )
            from .result_artifacts import export_legacy_estimator
            export_legacy_estimator(l2_model, X2_train_scaled, l2_dir)
            l2_test_proba = l2_model.predict_proba(X2_test_scaled)
            if is_binary_subtype:
                l2_test_pred = (l2_test_proba[:, 1] >= l2_threshold).astype(int)
            else:
                l2_test_pred = np.argmax(l2_test_proba, axis=1)

            l2_f1 = f1_score(y2_test, l2_test_pred, average="macro", zero_division=0)
            l2_precision = precision_score(y2_test, l2_test_pred, average="macro", zero_division=0)
            l2_recall = recall_score(y2_test, l2_test_pred, average="macro", zero_division=0)
            l2_pr_auc: Optional[float] = None
            l2_auc: Optional[float] = None
            if y2_test.nunique() > 1:
                if is_binary_subtype:
                    l2_auc = float(roc_auc_score(y2_test, l2_test_proba[:, 1]))
                    l2_pr_auc = float(average_precision_score(y2_test, l2_test_proba[:, 1]))
                else:
                    l2_auc = float(roc_auc_score(y2_test, l2_test_proba, multi_class="ovr", average="macro"))
                    l2_pr_auc = float(average_precision_score(
                        label_binarize(y2_test, classes=np.arange(len(l2_target_names))),
                        l2_test_proba,
                        average="macro"
                    ))

            l2_report = classification_report(
                y2_test, l2_test_pred,
                target_names=l2_target_names,
                zero_division=0,
            )
            print(
                f"  Level 2 direct etiology â€“ Macro F1: {l2_f1:.3f}"
                + (f"  |  ROC-AUC: {l2_auc:.3f}" if l2_auc is not None else "")
                + (f"  |  PR-AUC: {l2_pr_auc:.3f}" if l2_pr_auc is not None else "")
                + f"  |  Precision: {l2_precision:.3f}  |  Recall: {l2_recall:.3f}"
            )

            l2_confusion = confusion_matrix(
                y2_test,
                l2_test_pred,
                labels=np.arange(len(l2_target_names)),
            ).tolist()
            l2_pred_counts = pd.Series(l2_test_pred).map(
                {i: l2_target_names[i] for i in range(len(l2_target_names))}
            ).value_counts().to_dict()
            l2_true_counts = pd.Series(y2_test).map(
                {i: l2_target_names[i] for i in range(len(l2_target_names))}
            ).value_counts().to_dict()
            l2_report_text = _format_report_with_confusion(
                title="Level 2 Target Report",
                report_label="Target",
                report=l2_report,
                confusion=l2_confusion,
                predicted_counts=l2_pred_counts,
                actual_counts=l2_true_counts,
                binary_labels=(l2_target_names[0], l2_target_names[1]) if is_binary_subtype else None,
            )

            stage_pred_df = pd.DataFrame(index=X2_test_scaled.index)
            stage_pred_df["true"] = y2_test.values
            stage_pred_df["true_label"] = [l2_target_names[x] for x in y2_test.values]
            stage_pred_df["pred"] = l2_test_pred
            stage_pred_df["pred_label"] = [l2_target_names[x] for x in l2_test_pred]

            if is_binary_subtype:
                stage_pred_df["proba_positive"] = l2_test_proba[:, 1]
            else:
                for idx, class_name in enumerate(l2_target_names):
                    stage_pred_df[f"proba_{class_name}"] = l2_test_proba[:, idx]

            stage_pred_counts = stage_pred_df["pred_label"].value_counts().to_dict()
            stage_true_counts = stage_pred_df["true_label"].value_counts().to_dict()

            actual_direct_mode = (
                direct_mode
                if direct_mode != "auto"
                else ("binary" if is_binary_subtype else "multiclass")
            )
            stage2_summary = {
                "mode": "binary" if is_binary_subtype else "multiclass",
                "stage2_mode": actual_direct_mode,
                "classes": l2_target_names,
                "params": l2_params,
                "threshold": l2_threshold,
                "threshold_strategy": l2_threshold_strategy if is_binary_subtype else None,
                "positive_recall_target": recall_targets["level2_etiology"] if is_binary_subtype else None,
                "macro_f1": l2_f1,
                "roc_auc": l2_auc,
                "pr_auc": l2_pr_auc,
                "precision": l2_precision,
                "recall": l2_recall,
                "predicted_counts": stage_pred_counts,
                "actual_counts": stage_true_counts,
                "confusion_matrix": l2_confusion,
                "shaprfecv_features": l2_shap_feats,
                "features": l2_features,
            }

            if is_binary_subtype:
                stage2_summary["negative_label"] = l2_target_names[0]
                stage2_summary["positive_label"] = l2_target_names[1]
            
            # Level 2
            (l2_dir / f"report_{args.etiology_target}.txt").write_text(l2_report_text)
            (l2_dir / "summary.json").write_text(json.dumps({
                "mode": "direct_binary" if is_binary_subtype else "direct_multiclass",
                "stage2_mode": actual_direct_mode,
                "target": args.etiology_target,
                **stage2_summary,
            }, indent=2))

            l2_study.trials_dataframe().to_csv(
                l2_dir / "optuna_trials_direct_etiology.csv",
                index=False,
            )
            # Add error/margin info for direct binary subtype (similar to gate outputs)
            if is_binary_subtype:
                stage_pred_df["error_type"] = np.select(
                    [
                        (stage_pred_df["true"] == 0) & (stage_pred_df["pred"] == 0),
                        (stage_pred_df["true"] == 0) & (stage_pred_df["pred"] == 1),
                        (stage_pred_df["true"] == 1) & (stage_pred_df["pred"] == 0),
                        (stage_pred_df["true"] == 1) & (stage_pred_df["pred"] == 1),
                    ],
                    ["TN", "FP", "FN", "TP"],
                    default="NA",
                )
                stage_pred_df["margin_from_threshold"] = stage_pred_df["proba_positive"] - float(l2_threshold)
                stage_pred_df["abs_margin_from_threshold"] = stage_pred_df["margin_from_threshold"].abs()
                stage_pred_df = metadata_df.reindex(stage_pred_df.index).join(stage_pred_df)
                stage_pred_df.to_csv(l2_dir / "predictions_direct_etiology.csv", index_label="row_index")
            else:
                stage_pred_df = metadata_df.reindex(stage_pred_df.index).join(stage_pred_df)
                stage_pred_df.to_csv(
                    l2_dir / "predictions_direct_etiology.csv",
                    index_label="row_index",
                )

            all_summaries["level2_etiology"] = {
                "mode": "direct_binary" if is_binary_subtype else "direct_multiclass",
                "stage2_mode": actual_direct_mode,
                "target": args.etiology_target,
                "classes": l2_target_names,
                "threshold": l2_threshold,
                "macro_f1": l2_f1,
                "roc_auc": l2_auc,
                "pr_auc": l2_pr_auc,
                "precision": l2_precision,
                "recall": l2_recall,
                "predicted_counts": stage_pred_counts,
                "actual_counts": stage_true_counts,
                "confusion_matrix": l2_confusion,
            }

            all_summaries["l2_rfecv_scores"] = l2_rfecv_history
            
            # Save SHAP values for direct Level 2 etiology model
            if not skip_shap_values:
                save_shap_artifacts(
                    model=l2_model,
                    X_train=X2_train_scaled,
                    X_test=X2_test_scaled,
                    feature_names=l2_features,
                    explain_size=len(X2_test_scaled),
                    output_dir=l2_dir / "shap",
                    stage_name="level2_direct_etiology",
                    class_names=l2_target_names,
                    random_state=args.random_state,
                )

        else:
            # Stage 1: binary gate using the separate gate target
            # (e.g. infected_yes_no). Apply the optional foco hard filter
            # before fitting or evaluating the gate, so a urinary-only run
            # has a urinary-only gate and urinary-only Stage 2.
            hemo_gate_valid_train = (
                y_hemo_gate_train.notna()
                & l2_focus_train_mask
            )
            hemo_gate_valid_test = (
                y_hemo_gate_test.notna()
                & l2_focus_test_mask
            )

            if not hemo_gate_valid_train.any():
                raise ValueError(
                    "No non-null gate labels remain in train after the "
                    "Level-2 foco hard filter."
                )
            if not hemo_gate_valid_test.any():
                raise ValueError(
                    "No non-null gate labels remain in test after the "
                    "Level-2 foco hard filter."
                )

            y2_gate_train = (
                y_hemo_gate_train.loc[hemo_gate_valid_train].astype(str) != args.etiology_gate_negative_label
            ).astype(int)
            gate_test_mask = hemo_gate_valid_test
            y2_gate_test = (
                y_hemo_gate_test.loc[gate_test_mask].astype(str) != args.etiology_gate_negative_label
            ).astype(int)

            if y2_gate_train.nunique() < 2:
                raise ValueError(
                    "The Level-2 gate requires both gate-negative and "
                    "gate-positive training rows after foco filtering."
                )
            if y2_gate_test.nunique() < 2:
                raise ValueError(
                    "The Level-2 gate test subset contains only one class "
                    "after foco filtering, so gate metrics cannot be "
                    "evaluated reliably."
                )

            X2_gate_train_view, X2_gate_test_view = apply_feature_view(
                X_train, X_test,
                view_name=stage_feature_views["level2_gate"],
                view_config=feature_view_config,
                stage_name="level2_gate",
                output_dir=processing_dir,
            )
            X2_gate_train_base = X2_gate_train_view.loc[hemo_gate_valid_train].copy()
            X2_gate_test_base = X2_gate_test_view.loc[gate_test_mask].copy()
            X2_gate_train_base, X2_gate_test_base = apply_stage_correlation_filter(
                X2_gate_train_base, X2_gate_test_base,
                max_corr=args.max_corr,
                stage_name="level2_gate",
                output_dir=processing_dir,
            )

            rank_model_l2_gate = _build_ranking_model(args.model_type, y2_gate_train, args.random_state)
            if args.skip_rfecv:
                print("  Skipping RFECV for Level 2 Stage-1 â€“ using all features.")
                l2_gate_shap_feats = X2_gate_train_base.columns.tolist()
                l2_gate_rfecv_history = {}
            else:
                print("  Selecting Level 2 Stage-1 features by SHAP importance â€¦")
                l2_gate_shap_feats, l2_gate_rfecv_history = shap_rfecv(
                    rank_model_l2_gate, X2_gate_train_base, y2_gate_train, min_features=1, max_features=args.max_features, scoring="pr_auc",
                    output_csv_path=output_dir / "processing" / "l2_gate_rfecv_features.csv",
                )
            l2_gate_features = cap_features(
                l2_gate_shap_feats, X2_gate_train_base, y2_gate_train,
                args.max_features, args.random_state, args.model_type, rank_model=rank_model_l2_gate
            )

            scaler_l2_gate = MinMaxScaler()
            X2_gate_train_scaled = pd.DataFrame(
                scaler_l2_gate.fit_transform(X2_gate_train_base[l2_gate_features]),
                columns=l2_gate_features, index=X2_gate_train_base.index,
            )
            X2_gate_test_scaled = pd.DataFrame(
                scaler_l2_gate.transform(X2_gate_test_base[l2_gate_features]),
                columns=l2_gate_features, index=X2_gate_test_base.index,
            )

            sw_l2_gate = compute_balanced_sample_weight(y2_gate_train, w_train.reindex(y2_gate_train.index))
            print("  Optimising Level 2 Stage-1 binary gate model â€¦")
            l2_gate_params, l2_gate_threshold, l2_gate_study = _optimise_binary(
                X=X2_gate_train_scaled, y=y2_gate_train,
                n_splits=args.cv_splits,
                n_trials=args.binary_trials,
                random_state=args.random_state,
                sample_weight=sw_l2_gate,
                model_type=args.model_type,
                study_name=_study_name("l2_gate")
            )
            
            l2_gate_base = build_binary_model(args.model_type, l2_gate_params.copy())
            l2_gate_model = _fit_stratified_calibrated_ensemble(
                l2_gate_base, X2_gate_train_scaled, y2_gate_train,
                n_splits=min(5, args.cv_splits), random_state=args.random_state,
                method="isotonic", sample_weight=sw_l2_gate,
            )
            from .result_artifacts import export_legacy_estimator
            export_legacy_estimator(l2_gate_model, X2_gate_train_scaled, l2_dir / "gate_model")

            # Save SHAP values for Level 2 Stage-1 gate model
            if not skip_shap_values:
                save_shap_artifacts(
                    model=l2_gate_model,
                    X_train=X2_gate_train_scaled,
                    X_test=X2_gate_test_scaled,
                    feature_names=l2_gate_features,
                    explain_size=len(X2_gate_test_scaled),
                    output_dir=l2_dir / "shap",
                    stage_name="level2_gate",
                    class_names=["gate_negative", "gate_positive"],
                    random_state=args.random_state,
                )
            l2_gate_train_proba = pd.Series(
                _generate_stratified_calibrated_oof_binary(
                    X=X2_gate_train_scaled,
                    y=y2_gate_train,
                    best_params=l2_gate_params,
                    model_type=args.model_type,
                    n_splits=args.cv_splits,
                    random_state=args.random_state,
                    sample_weight=sw_l2_gate,
                    method="isotonic",
                ),
                index=X2_gate_train_scaled.index,
                name="l2_gate_proba",
            )

            l2_gate_optuna_threshold = l2_gate_threshold

            l2_gate_recall_target = recall_targets["level2_gate"]
            if l2_gate_recall_target is None:
                l2_gate_recall_target = getattr(args, "set_gate_recall", None)
            if l2_gate_recall_target is not None:
                l2_gate_threshold = _find_threshold_for_positive_recall(
                    y2_gate_train, y2_gate_train_proba,
                    target_recall=float(l2_gate_recall_target),
                )
                threshold_strategy = f"positive_gate_recall_{float(l2_gate_recall_target):.3f}"
            elif recall_at_specificity is not None:
                l2_gate_threshold, threshold_strategy = _select_binary_threshold(
                    y2_gate_train,
                    l2_gate_train_proba,
                    recall_at_specificity=args.optimize_recall_at_specificity,
                )
            else:
                threshold_strategy = "best_threshold"

            l2_gate_test_proba = l2_gate_model.predict_proba(X2_gate_test_scaled)[:, 1]
            l2_gate_test_proba = pd.Series(
                l2_gate_test_proba,
                index=X2_gate_test_scaled.index,
                name="l2_gate_proba",
            )
            l2_gate_test_pred = (l2_gate_test_proba >= l2_gate_threshold).astype(int)
            l2_gate_test_pred = pd.Series(l2_gate_test_pred, index=X2_gate_test_scaled.index, name="l2_gate_pred")
            l2_gate_train_pred = (l2_gate_train_proba >= l2_gate_threshold).astype(int)
            l2_gate_train_pred = pd.Series(
                l2_gate_train_pred, index=X2_gate_train_scaled.index, name="l2_gate_pred"
            )
            l2_gate_f1 = f1_score(y2_gate_test, l2_gate_test_pred, average="macro", zero_division=0)
            l2_gate_precision = precision_score(y2_gate_test, l2_gate_test_pred, average="macro", zero_division=0)
            l2_gate_recall = recall_score(y2_gate_test, l2_gate_test_pred, pos_label=1, zero_division=0)
            print(f"  Level 2 gate POSITIVE recall (culture-positive): {l2_gate_recall:.3f}")
            l2_gate_pr_auc: Optional[float] = None
            l2_gate_auc: Optional[float] = None
            if y2_gate_test.nunique() > 1:
                l2_gate_auc = float(roc_auc_score(y2_gate_test, l2_gate_test_proba))
                l2_gate_pr_auc = float(average_precision_score(y2_gate_test, l2_gate_test_proba))


            # Stage 2: predict the full Level-2 target among rows predicted gate-positive.
            # This keeps NEGATIVE as a valid subtype label (for gate false positives).
            subtype_train_mask = hemo_valid_train & hemo_gate_valid_train & (l2_gate_train_pred == 1)
            subtype_test_mask = (
                hemo_valid_test & hemo_gate_valid_test
                & (l2_gate_test_pred == 1)
            )

            X2_sub_train_view, X2_sub_test_view = apply_feature_view(
                X_train, X_test,
                view_name=stage_feature_views["level2_etiology"],
                view_config=feature_view_config,
                stage_name="level2_etiology",
                output_dir=processing_dir,
            )
            X2_sub_train_base = X2_sub_train_view.loc[subtype_train_mask].copy()
            X2_sub_test_base = X2_sub_test_view.loc[subtype_test_mask].copy()
            if args.l2_gate_proba_as_feature:
                print("  Adding Level 2 gate probability as a feature to Stage 2 subtype modelling.")
                X2_sub_train_base = X2_sub_train_base.join(
                    l2_gate_train_proba.loc[subtype_train_mask], how="left"
                )
                X2_sub_test_base = X2_sub_test_base.join(
                    l2_gate_test_proba.loc[subtype_test_mask], how="left"
                )
            X2_sub_train_base, X2_sub_test_base = apply_stage_correlation_filter(
                X2_sub_train_base, X2_sub_test_base,
                max_corr=args.max_corr,
                stage_name="level2_etiology",
                output_dir=processing_dir,
            )
            y2_sub_train_raw = y_hemo_train.loc[subtype_train_mask].astype(str)
            y2_sub_test_raw = y_hemo_test.loc[subtype_test_mask].astype(str)

            stage2_mode = args.etiology_stage2_mode
            if stage2_mode == "binary":
                print("  Stage 2 mode: binary GNB vs non-GNB")
                y2_sub_train_raw = _map_hemo_subtype_to_gnb_binary(y2_sub_train_raw)
                y2_sub_test_raw = _map_hemo_subtype_to_gnb_binary(y2_sub_test_raw)
            elif stage2_mode == "multiclass":
                print("  Stage 2 mode: multiclass (all etiology classes)")
            else:
                print("  Stage 2 mode: auto (binary if 2 classes else multiclass)")

            if y2_sub_train_raw.empty:
                raise ValueError(
                    "No train rows for Level 2 Stage-2 subtype after gating. "
                    "Check that the Level-2 gate target and Level-2 etiology target are present and aligned."
                )

            if stage2_mode == "binary" and y2_sub_train_raw.nunique() < 2:
                raise ValueError(
                    "Stage 2 binary mode requires both GNB and non-GNB labels in the training subset."
                )

            if stage2_mode == "binary" and set(y2_sub_train_raw.unique()) <= {"GNB", "non_GNB"}:
                label_map = {"non_GNB": 0, "GNB": 1}
                y2_sub_train = pd.Series(
                    y2_sub_train_raw.map(label_map).astype(int),
                    index=y2_sub_train_raw.index,
                    name="hemo_sub_enc",
                )

                subtype_test_mask = subtype_test_mask & y2_sub_test_raw.isin(label_map)
                X2_sub_test_base = X2_sub_test_base.loc[subtype_test_mask].copy()

                y2_sub_test_raw = y2_sub_test_raw.loc[subtype_test_mask].astype(str)
                y2_sub_test = pd.Series(
                    y2_sub_test_raw.map(label_map).astype(int),
                    index=y2_sub_test_raw.index,
                    name="hemo_sub_enc",
                )

                if X2_sub_test_base.empty:
                    raise ValueError(
                        "No test rows for Level 2 Stage-2 subtype after filtering to labels seen in training. "
                        "Verify the hemo target values and the train/test split."
                    )

                l2_target_names = ["non_GNB", "GNB"]
            else:
                le_l2 = LabelEncoder()
                y2_sub_train = pd.Series(
                    le_l2.fit_transform(y2_sub_train_raw),
                    index=y2_sub_train_raw.index,
                    name="hemo_sub_enc",
                )

                subtype_test_mask = subtype_test_mask & y2_sub_test_raw.isin(le_l2.classes_)

                X2_sub_test_base = X2_sub_test_base.loc[subtype_test_mask].copy()

                y2_sub_test_raw = y2_sub_test_raw.loc[subtype_test_mask].astype(str)
                y2_sub_test = pd.Series(
                    le_l2.transform(y2_sub_test_raw),
                    index=y2_sub_test_raw.index,
                    name="hemo_sub_enc",
                )

                if X2_sub_test_base.empty:
                    raise ValueError(
                        "No test rows for Level 2 Stage-2 subtype after filtering to labels seen in training. "
                        "Verify the hemo target values and the train/test split."
                    )

                l2_target_names = [str(c) for c in le_l2.classes_]
                is_binary_subtype = len(le_l2.classes_) == 2
            if stage2_mode == "binary" and set(y2_sub_train_raw.unique()) <= {"GNB", "non_GNB"}:
                is_binary_subtype = True

            print(f"  Positive hemo classes: {l2_target_names}")
            print(f"  Stage-2 train rows: {len(X2_sub_train_base)}  |  test rows: {len(X2_sub_test_base)}")

            rank_model_l2_sub = _build_ranking_model(args.model_type, y2_sub_train, args.random_state)
            if args.skip_rfecv:
                print("  Skipping RFECV for Level 2 Stage-2 â€“ using all features.")
                l2_shap_feats = X2_sub_train_base.columns.tolist()
                l2_rfecv_history = {}
            else:
                print("  Selecting Level 2 Stage-2 features by SHAP importance â€¦")
                l2_shap_feats, l2_rfecv_history = shap_rfecv(
                    rank_model_l2_sub, X2_sub_train_base, y2_sub_train, min_features=1, max_features=args.max_features, scoring="pr_auc",
                    output_csv_path=output_dir / "processing" / "l2_sub_rfecv_features.csv",
                )
            l2_features = cap_features(
                l2_shap_feats, X2_sub_train_base, y2_sub_train,
                args.max_features, args.random_state, args.model_type, rank_model=rank_model_l2_sub
            )
            print(f"  Stage-2 SHAP selection kept {len(l2_features)} features.")

            scaler_l2 = MinMaxScaler()
            X2_train_scaled = pd.DataFrame(
                scaler_l2.fit_transform(X2_sub_train_base[l2_features]),
                columns=l2_features, index=X2_sub_train_base.index,
            )
            X2_test_scaled = pd.DataFrame(
                scaler_l2.transform(X2_sub_test_base[l2_features]),
                columns=l2_features, index=X2_sub_test_base.index,
            )

            sw_l2 = compute_balanced_sample_weight(y2_sub_train, w_train.reindex(y2_sub_train.index))
            print("  Optimising Level 2 Stage-2 subtype model â€¦")
            if is_binary_subtype:
                l2_params, l2_threshold, l2_study = _optimise_binary(
                    X=X2_train_scaled, y=y2_sub_train,
                    n_splits=args.cv_splits,
                    n_trials=args.binary_trials,
                    random_state=args.random_state,
                    sample_weight=sw_l2,
                    model_type=args.model_type,
                    study_name=_study_name("l2_sub_bin")
                )
                l2_optuna_threshold = l2_threshold
                l2_calibrated_oof = _generate_stratified_calibrated_oof_binary(
                    X=X2_train_scaled,
                    y=y2_sub_train,
                    best_params=l2_params,
                    model_type=args.model_type,
                    n_splits=args.cv_splits,
                    random_state=args.random_state,
                    sample_weight=sw_l2,
                    method="isotonic",
                )
                l2_recall_target = recall_targets["level2_etiology"]
                if l2_recall_target is not None:
                    l2_threshold = _find_threshold_for_positive_recall(
                        y2_sub_train, l2_calibrated_oof, target_recall=l2_recall_target
                    )
                    l2_threshold_strategy = f"positive_recall_{l2_recall_target:.3f}"
                else:
                    l2_threshold, l2_threshold_strategy = _select_binary_threshold(
                        y2_sub_train, l2_calibrated_oof,
                        recall_at_specificity=recall_at_specificity,
                    )
                l2_base = build_binary_model(args.model_type, l2_params.copy())
            else:
                l2_params, l2_study = _optimise_multiclass(
                    X=X2_train_scaled, y=y2_sub_train,
                    n_splits=args.cv_splits,
                    n_trials=args.binary_trials,
                    random_state=args.random_state,
                    sample_weight=sw_l2,
                    model_type=args.model_type,
                    num_classes=len(le_l2.classes_),
                    study_name=_study_name("l2_sub_multi")
                )
                l2_threshold = None
                l2_base = build_multiclass_model(args.model_type, l2_params.copy(), len(le_l2.classes_))

            l2_model = _fit_stratified_calibrated_ensemble(
                l2_base, X2_train_scaled, y2_sub_train,
                n_splits=min(5, args.cv_splits), random_state=args.random_state,
                method="isotonic", sample_weight=sw_l2,
            )
            from .result_artifacts import export_legacy_estimator
            export_legacy_estimator(l2_model, X2_train_scaled, l2_dir)

            # Save SHAP values for Level 2 Stage-2 subtype model
            if not skip_shap_values:
                save_shap_artifacts(
                    model=l2_model,
                    X_train=X2_train_scaled,
                    X_test=X2_test_scaled,
                    feature_names=l2_features,
                    explain_size=len(X2_test_scaled),
                    output_dir=l2_dir / "shap",
                    stage_name="level2_subtype",
                    class_names=l2_target_names,
                    random_state=args.random_state,
                )
            l2_test_proba = l2_model.predict_proba(X2_test_scaled)
            if is_binary_subtype:
                l2_test_pred = (l2_test_proba[:, 1] >= l2_threshold).astype(int)
            else:
                l2_test_pred = np.argmax(l2_test_proba, axis=1)

            l2_f1 = f1_score(y2_sub_test, l2_test_pred, average="macro", zero_division=0)
            l2_precision = precision_score(y2_sub_test, l2_test_pred, average="macro", zero_division=0)
            l2_recall = recall_score(y2_sub_test, l2_test_pred, average="macro", zero_division=0)
            l2_pr_auc: Optional[float] = None
            l2_auc: Optional[float] = None
            if y2_sub_test.nunique() > 1:
                if is_binary_subtype:
                    l2_auc = float(roc_auc_score(y2_sub_test, l2_test_proba[:, 1]))
                    l2_pr_auc = float(average_precision_score(y2_sub_test, l2_test_proba[:, 1]))
                else:
                    l2_auc = float(roc_auc_score(y2_sub_test, l2_test_proba, multi_class="ovr", average="macro"))
                    l2_pr_auc = float(average_precision_score(
                        label_binarize(y2_sub_test, classes=np.arange(len(le_l2.classes_))),
                        l2_test_proba,
                        average="macro"
                    ))

            l2_report = classification_report(
                y2_sub_test, l2_test_pred,
                target_names=l2_target_names,
                zero_division=0,
            )
            print(
                f"  Level 2 Stage-1 gate â€“ Macro F1: {l2_gate_f1:.3f}"
                + (f"  |  ROC-AUC: {l2_gate_auc:.3f}" if l2_gate_auc is not None else "")
                + (f"  |  PR-AUC: {l2_gate_pr_auc:.3f}" if l2_gate_pr_auc is not None else "")
                + f"  |  Precision: {l2_gate_precision:.3f}  |  Recall: {l2_gate_recall:.3f}"
            )
            print(
                f"  Level 2 Stage-2 subtype â€“ Macro F1: {l2_f1:.3f}"
                + (f"  |  ROC-AUC: {l2_auc:.3f}" if l2_auc is not None else "")
                + (f"  |  PR-AUC: {l2_pr_auc:.3f}" if l2_pr_auc is not None else "")
                + f"  |  Precision: {l2_precision:.3f}  |  Recall: {l2_recall:.3f}"
            )

            stage1_confusion = confusion_matrix(y2_gate_test, l2_gate_test_pred, labels=[0, 1]).tolist()
            stage1_pred_counts = {
                "gate_negative": int((l2_gate_test_pred == 0).sum()),
                "gate_positive": int((l2_gate_test_pred == 1).sum()),
            }
            stage1_true_counts = {
                "gate_negative": int((y2_gate_test == 0).sum()),
                "gate_positive": int((y2_gate_test == 1).sum()),
            }

            stage1_report_text = _format_report_with_confusion(
                title="Stage 1 Gate Report",
                report_label="Binary gate",
                report=classification_report(
                    y2_gate_test,
                    l2_gate_test_pred,
                    target_names=["gate_negative", "gate_positive"],
                    zero_division=0,
                ),
                confusion=stage1_confusion,
                predicted_counts=stage1_pred_counts,
                actual_counts=stage1_true_counts,
                binary_labels=("gate_negative", "gate_positive"),
            )

            (l2_dir / f"report_gate_{args.etiology_gate_target}.txt").write_text(stage1_report_text)

            l2_gate_study.trials_dataframe().to_csv(l2_dir / "optuna_trials_stage1_gate.csv", index=False)
            l2_study.trials_dataframe().to_csv(l2_dir / "optuna_trials_stage2_subtype.csv", index=False)

            stage2_pred_df = pd.DataFrame(index=X2_test_scaled.index)
            stage2_pred_df["true"] = y2_sub_test.values
            stage2_pred_df["true_label"] = [l2_target_names[x] for x in y2_sub_test.values]
            stage2_pred_df["pred"] = l2_test_pred
            stage2_pred_df["pred_label"] = [l2_target_names[x] for x in l2_test_pred]

            if is_binary_subtype:
                stage2_pred_df["proba_positive"] = l2_test_proba[:, 1]
            else:
                for idx, class_name in enumerate(l2_target_names):
                    stage2_pred_df[f"proba_{class_name}"] = l2_test_proba[:, idx]

            stage2_pred_counts = stage2_pred_df["pred_label"].value_counts().to_dict()
            stage2_true_counts = stage2_pred_df["true_label"].value_counts().to_dict()

            stage2_confusion = confusion_matrix(
                y2_sub_test,
                l2_test_pred,
                labels=np.arange(len(l2_target_names)),
            ).tolist()

            stage2_report_text = _format_report_with_confusion(
                title="Stage 2 Staged Target Report",
                report_label="Staged target",
                report=l2_report,
                confusion=stage2_confusion,
                predicted_counts=stage2_pred_counts,
                actual_counts=stage2_true_counts,
                binary_labels=(l2_target_names[0], l2_target_names[1]) if is_binary_subtype else None,
            )

            (l2_dir / f"report_staged_{args.etiology_target}.txt").write_text(stage2_report_text)

            actual_stage2_mode = (
                stage2_mode
                if stage2_mode != "auto"
                else ("binary" if is_binary_subtype else "multiclass")
            )
            stage2_summary = {
                "mode": "binary" if is_binary_subtype else "multiclass",
                "stage2_mode": actual_stage2_mode,
                "classes": l2_target_names,
                "params": l2_params,
                "threshold": l2_threshold,
                "macro_f1": l2_f1,
                "roc_auc": l2_auc,
                "pr_auc": l2_pr_auc,
                "precision": l2_precision,
                "recall": l2_recall,
                "gate_proba_feature": args.l2_gate_proba_as_feature,
                "predicted_counts": stage2_pred_counts,
                "actual_counts": stage2_true_counts,
                "confusion_matrix": stage2_confusion,
                "shaprfecv_features": l2_shap_feats,
                "features": l2_features,
            }

            if is_binary_subtype:
                stage2_summary["negative_label"] = l2_target_names[0]
                stage2_summary["positive_label"] = l2_target_names[1]

            (l2_dir / "summary.json").write_text(json.dumps({
                "mode": "two_stage_binary" if is_binary_subtype else "two_stage_multiclass",
                "stage1_gate": {
                    "negative_label": args.etiology_gate_negative_label,
                    "positive_label": f"not_{args.etiology_gate_negative_label}",
                    "params": l2_gate_params,
                    "optuna_threshold": l2_gate_optuna_threshold,
                    "threshold": l2_gate_threshold,
                    "threshold_strategy": threshold_strategy,
                    "positive_recall_target": recall_targets["level2_gate"],
                    "macro_f1": l2_gate_f1,
                    "roc_auc": l2_gate_auc,
                    "pr_auc": l2_gate_pr_auc,
                    "precision": l2_gate_precision,
                    "recall": l2_gate_recall,
                    "predicted_true": stage1_pred_counts["gate_positive"],
                    "predicted_false": stage1_pred_counts["gate_negative"],
                    "real_true": stage1_true_counts["gate_positive"],
                    "real_false": stage1_true_counts["gate_negative"],
                    "confusion_matrix": stage1_confusion,
                    "shaprfecv_features": l2_gate_shap_feats,
                    "features": l2_gate_features,
                },
                "stage2_subtype": stage2_summary,
            }, indent=2))

            l2_gate_study.trials_dataframe().to_csv(
                l2_dir / "optuna_trials_stage1_gate.csv",
                index=False,
            )
            l2_study.trials_dataframe().to_csv(
                l2_dir / "optuna_trials_stage2_subtype.csv",
                index=False,
            )

            l2_gate_pred_df = pd.DataFrame({
                "true": y2_gate_test.values,
                "pred": l2_gate_test_pred.values,
                "proba": l2_gate_test_proba.values,
            }, index=X2_gate_test_scaled.index)

            l2_gate_pred_df["true_label"] = np.where(
                l2_gate_pred_df["true"] == 1,
                "gate_positive",
                "gate_negative",
            )

            l2_gate_pred_df["pred_label"] = np.where(
                l2_gate_pred_df["pred"] == 1,
                "gate_positive",
                "gate_negative",
            )

            l2_gate_pred_df["error_type"] = np.select(
                [
                    (l2_gate_pred_df["true"] == 0) & (l2_gate_pred_df["pred"] == 0),
                    (l2_gate_pred_df["true"] == 0) & (l2_gate_pred_df["pred"] == 1),
                    (l2_gate_pred_df["true"] == 1) & (l2_gate_pred_df["pred"] == 0),
                    (l2_gate_pred_df["true"] == 1) & (l2_gate_pred_df["pred"] == 1),
                ],
                ["TN", "FP", "FN", "TP"],
                default="NA",
            )

            l2_gate_pred_df["margin_from_threshold"] = (
                l2_gate_pred_df["proba"] - l2_gate_threshold
            )

            l2_gate_pred_df["abs_margin_from_threshold"] = (
                l2_gate_pred_df["margin_from_threshold"].abs()
            )

            l2_gate_pred_df = metadata_df.reindex(l2_gate_pred_df.index).join(l2_gate_pred_df)

            l2_gate_pred_df.to_csv(
                l2_dir / "predictions_stage1_gate.csv",
                index_label="row_index",
            )

            stage2_pred_df = metadata_df.reindex(stage2_pred_df.index).join(stage2_pred_df)

            stage2_pred_df.to_csv(
                l2_dir / "predictions_stage2_subtype.csv",
                index_label="row_index",
            )

            # For binary subtype, add error/margin files similar to gate outputs
            if is_binary_subtype:
                stage2_pred_df["error_type"] = np.select(
                    [
                        (stage2_pred_df["true"] == 0) & (stage2_pred_df["pred"] == 0),
                        (stage2_pred_df["true"] == 0) & (stage2_pred_df["pred"] == 1),
                        (stage2_pred_df["true"] == 1) & (stage2_pred_df["pred"] == 0),
                        (stage2_pred_df["true"] == 1) & (stage2_pred_df["pred"] == 1),
                    ],
                    ["TN", "FP", "FN", "TP"],
                    default="NA",
                )
                stage2_pred_df["margin_from_threshold"] = stage2_pred_df["proba_positive"] - float(l2_threshold)
                stage2_pred_df["abs_margin_from_threshold"] = stage2_pred_df["margin_from_threshold"].abs()

                stage2_pred_df.to_csv(l2_dir / "predictions_stage2_subtype.csv", index_label="row_index")

            actual_stage2_mode = (
                stage2_mode
                if stage2_mode != "auto"
                else ("binary" if is_binary_subtype else "multiclass")
            )
            all_summaries["level2_etiology"] = {
                "mode": "two_stage_binary" if is_binary_subtype else "two_stage_multiclass_positive_gate",
                "stage2_mode": actual_stage2_mode,
                "stage1_gate": {
                    "macro_f1": l2_gate_f1,
                    "roc_auc": l2_gate_auc,
                    "pr_auc": l2_gate_pr_auc,
                    "precision": l2_gate_precision,
                    "recall": l2_gate_recall,
                    "negative_label": args.etiology_gate_negative_label,
                    "positive_label": f"not_{args.etiology_gate_negative_label}",
                    "threshold": l2_gate_threshold,
                    "gate_proba_feature": args.l2_gate_proba_as_feature,
                    "predicted_true": stage1_pred_counts["gate_positive"],
                    "predicted_false": stage1_pred_counts["gate_negative"],
                    "real_true": stage1_true_counts["gate_positive"],
                    "real_false": stage1_true_counts["gate_negative"],
                    "confusion_matrix": stage1_confusion,
                },
                "stage2_subtype": {
                    "mode": "binary" if is_binary_subtype else "multiclass",
                    "stage2_mode": actual_stage2_mode,
                    "classes": l2_target_names,
                    "threshold": l2_threshold,
                    "predicted_counts": stage2_pred_counts,
                    "actual_counts": stage2_true_counts,
                },
            }

            all_summaries["l2_gate_rfecv_scores"] = l2_gate_rfecv_history
            all_summaries["l2_stage2_rfecv_scores"] = l2_rfecv_history

    # ==================================================================
    # LEVEL 3 â€“ resistente_cefalosporina
    # ==================================================================
    print("\n" + "=" * 60)
    print("LEVEL 3: resistente_cefalosporina")

    if args.skip_level3:
        print("  Skipped Level 3 by flag.")
        all_summaries["level3_cefalosporina"] = {"skipped": True}
        (output_dir / "aggregate_summary.json").write_text(json.dumps(all_summaries, indent=2))
        (output_dir / "final_report.json").write_text(json.dumps({
            key: all_summaries.get(key) for key in
            ("level1_sepsis", "level2_etiology", "level3_cefalosporina")
        }, indent=2))
        print("\n" + "=" * 60)
        print("COMPLETED.  Results saved in:", output_dir)
        return

    print("=" * 60)

    l3_dir = output_dir / "level3_cefalosporina"
    l3_dir.mkdir(exist_ok=True)

    # Optional foco hard filter for Level 3 resistance (similar to Level 2).
    l3_focus_train_mask = _build_focus_mask(foco_train, getattr(args, "level3_focus", []))
    l3_focus_test_mask = _build_focus_mask(foco_test, getattr(args, "level3_focus", []))
    if getattr(args, "level3_focus", []):
        print(
            "  Level 3 pre-resistance foco hard filter: "
            f"{args.level3_focus}"
        )
        print(
            "  Rows retained by foco filter â€“ "
            f"train: {int(l3_focus_train_mask.sum())}/{len(l3_focus_train_mask)}"
            f"  |  test: {int(l3_focus_test_mask.sum())}/{len(l3_focus_test_mask)}"
        )

    # ------------------------------------------------------------------
    # Level 3 resistance population mode
    # ------------------------------------------------------------------
    # Supported modes:
    #   gated:
    #       reuse the Level-2 gate. Train resistance on TRUE culture-positive
    #       rows and test only on rows predicted culture-positive by Level 2.
    #   resistance_gate:
    #       train an independent culture-positive/culture-negative gate for
    #       Level 3, then test resistance only on rows predicted positive by
    #       this Level-3 gate. This works even when Level 2 etiology is direct.
    #   direct:
    #       train/test on every row with a non-null resistance target. This is
    #       independent of Level 2 and works with --skip-l2-gate.
    #   true_positive_only:
    #       train/test only on TRUE culture-positive rows, without using gate
    #       predictions. Useful as an oracle/benchmark population.
    #
    # Backward-compatible "auto":
    #   - direct when Level 2 or its gate is skipped
    #   - gated otherwise
    requested_resistance_mode = getattr(args, "resistance_mode", "auto")
    if requested_resistance_mode == "auto":
        resistance_mode = (
            "direct"
            if args.skip_level2 or args.skip_l2_gate or getattr(args, "skip_l3_gate", False)
            else "gated"
        )
    else:
        resistance_mode = requested_resistance_mode

    if resistance_mode not in {
        "gated",
        "resistance_gate",
        "direct",
        "true_positive_only",
    }:
        raise ValueError(
            f"Unknown resistance_mode={resistance_mode!r}. "
            "Expected 'auto', 'gated', 'resistance_gate', 'direct', "
            "or 'true_positive_only'."
        )

    if getattr(args, "skip_l3_gate", False) and resistance_mode in {"gated", "resistance_gate"}:
        raise ValueError(
            "Conflicting options: --skip-l3-gate cannot be used with "
            "resistance_mode='gated' or 'resistance_gate'."
        )

    print(f"  Level 3 resistance mode: {resistance_mode}")

    # These are populated for gate-based Level-3 modes and later reused by
    # end-to-end cascade accounting.
    resistance_gate_summary: Optional[dict[str, Any]] = None
    cascade_gate_test_pred: Optional[pd.Series] = None
    cascade_y_gate_test: Optional[pd.Series] = None
    cascade_gate_mode: Optional[str] = None
    cascade_gate_proba: Optional[pd.Series] = None

    if resistance_mode == "gated":
        if args.skip_level2 or args.skip_l2_gate:
            raise ValueError(
                "Level 3 resistance_mode='gated' requires Level 2 gate "
                "predictions. Use resistance_mode='direct', "
                "'true_positive_only', or 'resistance_gate' when skipping "
                "the Level-2 gate."
            )

        # TRAIN: true culture-positive rows.
        hemo_pos_train_mask = (
            y_hemo_gate_train.notna()
            & (
                y_hemo_gate_train.astype(str)
                != args.etiology_gate_negative_label
            )
            & l3_focus_train_mask
        )

        # TEST: rows predicted culture-positive by Level 2 gate.
        predicted_hemo_positive_idx = l2_gate_test_pred[
            l2_gate_test_pred == 1
        ].index
        hemo_pos_test_mask = (
            y_hemo_gate_test.notna()
            & X_test.index.isin(predicted_hemo_positive_idx)
            & l3_focus_test_mask
        )

        cef_valid_train_mask = y_cef_train.notna() & hemo_pos_train_mask
        cef_valid_test_mask = y_cef_test.notna() & hemo_pos_test_mask

        cascade_gate_test_pred = l2_gate_test_pred
        cascade_y_gate_test = y2_gate_test
        cascade_gate_mode = "level2_gate_reused"
        cascade_gate_proba = l2_gate_test_proba

        print(
            f"  Level 3: training on true culture-positive rows "
            f"({int(hemo_pos_train_mask.sum())} samples)"
        )
        print(
            f"  Level 3: testing on Level-2 predicted culture-positive rows "
            f"({int(hemo_pos_test_mask.sum())} samples)"
        )

    elif resistance_mode == "true_positive_only":
        print("  Oracle hard-filter mode selected: using true Level-2 positive rows only; no gate is trained.")

    elif resistance_mode == "resistance_gate":
        # Independent Level-3 culture gate. This is intentionally separate
        # from the Level-2 etiology workflow, so direct etiology can still be
        # combined with gate-filtered resistance prediction.
        l3_gate_target_train = y_resistance_gate_train
        l3_gate_target_test = y_resistance_gate_test
        gate_valid_train = l3_gate_target_train.notna() & l3_focus_train_mask
        gate_valid_test = l3_gate_target_test.notna() & l3_focus_test_mask

        if not gate_valid_train.any():
            raise ValueError(
                "No non-null Level-3 resistance gate labels in train. "
                f"Check --resistance-gate-target {args.resistance_gate_target!r}."
            )
        if not gate_valid_test.any():
            raise ValueError(
                "No non-null Level-3 resistance gate labels in test. "
                f"Check --resistance-gate-target {args.resistance_gate_target!r}."
            )

        y3_gate_train = (
            l3_gate_target_train.loc[gate_valid_train].astype(str)
            != args.resistance_gate_negative_label
        ).astype(int)
        y3_gate_test = (
            l3_gate_target_test.loc[gate_valid_test].astype(str)
            != args.resistance_gate_negative_label
        ).astype(int)

        X3_gate_train_view, X3_gate_test_view = apply_feature_view(
            X_train,
            X_test,
            view_name=stage_feature_views["level2_gate"],
            view_config=feature_view_config,
            stage_name="level3_resistance_gate",
            output_dir=processing_dir,
        )
        X3_gate_train_base = X3_gate_train_view.loc[gate_valid_train].copy()
        X3_gate_test_base = X3_gate_test_view.loc[gate_valid_test].copy()
        X3_gate_train_base, X3_gate_test_base = apply_stage_correlation_filter(
            X3_gate_train_base,
            X3_gate_test_base,
            max_corr=args.max_corr,
            stage_name="level3_resistance_gate",
            output_dir=processing_dir,
        )

        rank_model_l3_gate = _build_ranking_model(
            args.model_type,
            y3_gate_train,
            args.random_state,
        )
        if args.skip_rfecv:
            print("  Skipping RFECV for Level 3 resistance gate â€“ using all features.")
            l3_gate_shap_feats = X3_gate_train_base.columns.tolist()
            l3_gate_rfecv_history = {}
        else:
            print("  Selecting Level 3 resistance-gate features by SHAP importance â€¦")
            l3_gate_shap_feats, l3_gate_rfecv_history = shap_rfecv(
                rank_model_l3_gate,
                X3_gate_train_base,
                y3_gate_train,
                min_features=1,
                max_features=args.max_features,
                scoring="pr_auc",
                output_csv_path=(
                    output_dir
                    / "processing"
                    / "l3_resistance_gate_rfecv_features.csv"
                ),
            )

        l3_gate_features = cap_features(
            l3_gate_shap_feats,
            X3_gate_train_base,
            y3_gate_train,
            args.max_features,
            args.random_state,
            args.model_type,
            rank_model=rank_model_l3_gate,
        )

        scaler_l3_gate = MinMaxScaler()
        X3_gate_train_scaled = pd.DataFrame(
            scaler_l3_gate.fit_transform(X3_gate_train_base[l3_gate_features]),
            columns=l3_gate_features,
            index=X3_gate_train_base.index,
        )
        X3_gate_test_scaled = pd.DataFrame(
            scaler_l3_gate.transform(X3_gate_test_base[l3_gate_features]),
            columns=l3_gate_features,
            index=X3_gate_test_base.index,
        )

        sw_l3_gate = compute_balanced_sample_weight(
            y3_gate_train,
            w_train.reindex(y3_gate_train.index),
        )
        print("  Optimising independent Level 3 resistance gate model â€¦")
        l3_gate_params, l3_gate_threshold, l3_gate_study = _optimise_binary(
            X=X3_gate_train_scaled,
            y=y3_gate_train,
            n_splits=args.cv_splits,
            n_trials=args.binary_trials,
            random_state=args.random_state,
            sample_weight=sw_l3_gate,
            model_type=args.model_type,
            study_name=_study_name("l3_resistance_gate"),
        )

        l3_gate_base = build_binary_model(
            args.model_type,
            l3_gate_params.copy(),
        )
        l3_gate_model = _fit_stratified_calibrated_ensemble(
            l3_gate_base,
            X3_gate_train_scaled,
            y3_gate_train,
            n_splits=min(5, args.cv_splits),
            random_state=args.random_state,
            method="isotonic",
            sample_weight=sw_l3_gate,
        )
        from .result_artifacts import export_legacy_estimator
        export_legacy_estimator(l3_gate_model, X3_gate_train_scaled, l3_dir / "gate_model")

        if not skip_shap_values:
            save_shap_artifacts(
                model=l3_gate_model,
                X_train=X3_gate_train_scaled,
                X_test=X3_gate_test_scaled,
                feature_names=l3_gate_features,
                explain_size=len(X3_gate_test_scaled),
                output_dir=l3_dir / "shap",
                stage_name="level3_resistance_gate",
                class_names=["gate_negative", "gate_positive"],
                random_state=args.random_state,
            )

        l3_gate_train_proba = pd.Series(
            _generate_stratified_calibrated_oof_binary(
                X=X3_gate_train_scaled,
                y=y3_gate_train,
                best_params=l3_gate_params,
                model_type=args.model_type,
                n_splits=args.cv_splits,
                random_state=args.random_state,
                sample_weight=sw_l3_gate,
                method="isotonic",
            ),
            index=X3_gate_train_scaled.index,
            name="l3_resistance_gate_proba",
        )

        l3_gate_optuna_threshold = l3_gate_threshold
        resistance_gate_recall = getattr(
            args,
            "set_resistance_gate_recall",
            None,
        )

        l3_gate_recall_target = recall_targets["level3_gate"]
        if l3_gate_recall_target is None:
            l3_gate_recall_target = resistance_gate_recall
        if l3_gate_recall_target is not None:
            l3_gate_threshold = _find_threshold_for_positive_recall(
                y3_gate_train, l3_gate_train_proba,
                target_recall=float(l3_gate_recall_target),
            )
            l3_gate_threshold_strategy = (
                f"positive_gate_recall_{float(l3_gate_recall_target):.3f}"
            )
        elif getattr(args, "optimize_recall_at_specificity", None) is not None:
            l3_gate_threshold, l3_gate_threshold_strategy = _select_binary_threshold(
                y3_gate_train,
                l3_gate_train_proba,
                recall_at_specificity=args.optimize_recall_at_specificity,
            )
        else:
            l3_gate_threshold_strategy = "best_threshold"

        l3_gate_test_proba = pd.Series(
            l3_gate_model.predict_proba(X3_gate_test_scaled)[:, 1],
            index=X3_gate_test_scaled.index,
            name="l3_resistance_gate_proba",
        )
        l3_gate_test_pred = pd.Series(
            (l3_gate_test_proba >= l3_gate_threshold).astype(int),
            index=X3_gate_test_scaled.index,
            name="l3_resistance_gate_pred",
        )
        l3_gate_train_pred = pd.Series(
            (l3_gate_train_proba >= l3_gate_threshold).astype(int),
            index=X3_gate_train_scaled.index,
            name="l3_resistance_gate_pred",
        )

        l3_gate_f1 = f1_score(
            y3_gate_test,
            l3_gate_test_pred,
            average="macro",
            zero_division=0,
        )
        l3_gate_precision = precision_score(
            y3_gate_test,
            l3_gate_test_pred,
            average="macro",
            zero_division=0,
        )
        l3_gate_recall = recall_score(
            y3_gate_test,
            l3_gate_test_pred,
            pos_label=1,
            zero_division=0,
        )
        print(f"  Level 3 resistance gate POSITIVE recall (culture-positive): {l3_gate_recall:.3f}")
        l3_gate_auc: Optional[float] = None
        l3_gate_pr_auc: Optional[float] = None
        if y3_gate_test.nunique() > 1:
            l3_gate_auc = float(roc_auc_score(y3_gate_test, l3_gate_test_proba))
            l3_gate_pr_auc = float(
                average_precision_score(y3_gate_test, l3_gate_test_proba)
            )

        l3_gate_confusion = confusion_matrix(
            y3_gate_test,
            l3_gate_test_pred,
            labels=[0, 1],
        ).tolist()
        l3_gate_pred_counts = {
            "gate_negative": int((l3_gate_test_pred == 0).sum()),
            "gate_positive": int((l3_gate_test_pred == 1).sum()),
        }
        l3_gate_true_counts = {
            "gate_negative": int((y3_gate_test == 0).sum()),
            "gate_positive": int((y3_gate_test == 1).sum()),
        }

        l3_gate_report_text = _format_report_with_confusion(
            title="Level 3 Independent Resistance Gate Report",
            report_label="Resistance gate",
            report=classification_report(
                y3_gate_test,
                l3_gate_test_pred,
                target_names=["gate_negative", "gate_positive"],
                zero_division=0,
            ),
            confusion=l3_gate_confusion,
            predicted_counts=l3_gate_pred_counts,
            actual_counts=l3_gate_true_counts,
            binary_labels=("gate_negative", "gate_positive"),
        )
        (l3_dir / f"report_resistance_gate_{args.etiology_gate_target}.txt").write_text(
            l3_gate_report_text
        )
        l3_gate_study.trials_dataframe().to_csv(
            l3_dir / "optuna_trials_resistance_gate.csv",
            index=False,
        )

        l3_gate_pred_df = pd.DataFrame(
            {
                "true": y3_gate_test.values,
                "pred": l3_gate_test_pred.values,
                "proba": l3_gate_test_proba.values,
            },
            index=X3_gate_test_scaled.index,
        )
        l3_gate_pred_df["true_label"] = np.where(
            l3_gate_pred_df["true"] == 1,
            "gate_positive",
            "gate_negative",
        )
        l3_gate_pred_df["pred_label"] = np.where(
            l3_gate_pred_df["pred"] == 1,
            "gate_positive",
            "gate_negative",
        )
        l3_gate_pred_df["error_type"] = np.select(
            [
                (l3_gate_pred_df["true"] == 0)
                & (l3_gate_pred_df["pred"] == 0),
                (l3_gate_pred_df["true"] == 0)
                & (l3_gate_pred_df["pred"] == 1),
                (l3_gate_pred_df["true"] == 1)
                & (l3_gate_pred_df["pred"] == 0),
                (l3_gate_pred_df["true"] == 1)
                & (l3_gate_pred_df["pred"] == 1),
            ],
            ["TN", "FP", "FN", "TP"],
            default="NA",
        )
        l3_gate_pred_df["margin_from_threshold"] = (
            l3_gate_pred_df["proba"] - l3_gate_threshold
        )
        l3_gate_pred_df["abs_margin_from_threshold"] = (
            l3_gate_pred_df["margin_from_threshold"].abs()
        )
        l3_gate_pred_df = metadata_df.reindex(l3_gate_pred_df.index).join(
            l3_gate_pred_df
        )
        l3_gate_pred_df.to_csv(
            l3_dir / "predictions_resistance_gate.csv",
            index_label="row_index",
        )

        hemo_pos_train_mask = (
            y_hemo_gate_train.notna()
            & (
                y_hemo_gate_train.astype(str)
                != args.etiology_gate_negative_label
            )
        )
        hemo_pos_test_mask = (
            y_hemo_gate_test.notna()
            & X_test.index.isin(l3_gate_test_pred[l3_gate_test_pred == 1].index)
        )

        cef_valid_train_mask = y_cef_train.notna() & hemo_pos_train_mask
        cef_valid_test_mask = y_cef_test.notna() & hemo_pos_test_mask

        resistance_gate_summary = {
            "negative_label": args.resistance_gate_negative_label,
            "positive_label": f"not_{args.resistance_gate_negative_label}",
            "params": l3_gate_params,
            "optuna_threshold": l3_gate_optuna_threshold,
            "threshold": l3_gate_threshold,
            "threshold_strategy": l3_gate_threshold_strategy,
            "positive_recall_target": recall_targets["level3_gate"],
            "macro_f1": l3_gate_f1,
            "roc_auc": l3_gate_auc,
            "pr_auc": l3_gate_pr_auc,
            "precision": l3_gate_precision,
            "recall_positive": l3_gate_recall,
            "recall_macro": recall_score(y3_gate_test, l3_gate_test_pred, average="macro", zero_division=0),
            "predicted_true": l3_gate_pred_counts["gate_positive"],
            "predicted_false": l3_gate_pred_counts["gate_negative"],
            "real_true": l3_gate_true_counts["gate_positive"],
            "real_false": l3_gate_true_counts["gate_negative"],
            "confusion_matrix": l3_gate_confusion,
            "shaprfecv_features": l3_gate_shap_feats,
            "features": l3_gate_features,
        }

        cascade_gate_test_pred = l3_gate_test_pred
        cascade_y_gate_test = y3_gate_test
        cascade_gate_mode = "level3_resistance_gate"
        cascade_gate_proba = l3_gate_test_proba

        print(
            f"  Level 3 resistance gate â€“ Macro F1: {l3_gate_f1:.3f}"
            + (f"  |  ROC-AUC: {l3_gate_auc:.3f}" if l3_gate_auc is not None else "")
            + (f"  |  PR-AUC: {l3_gate_pr_auc:.3f}" if l3_gate_pr_auc is not None else "")
            + f"  |  Precision: {l3_gate_precision:.3f}  |  Recall: {l3_gate_recall:.3f}"
        )
        print(
            f"  Level 3: training resistance on true culture-positive rows "
            f"({int(cef_valid_train_mask.sum())} valid resistance targets)"
        )
        print(
            f"  Level 3: testing resistance on independent-gate predicted "
            f"culture-positive rows ({int(cef_valid_test_mask.sum())} "
            "valid resistance targets)"
        )

    elif resistance_mode == "direct":
        # Fully independent direct resistance prediction.
        cef_valid_train_mask = y_cef_train.notna() & l3_focus_train_mask
        cef_valid_test_mask = y_cef_test.notna() & l3_focus_test_mask

        print(
            f"  Level 3: direct resistance training on all rows with valid "
            f"target ({int(cef_valid_train_mask.sum())} samples)"
        )
        print(
            f"  Level 3: direct resistance testing on all rows with valid "
            f"target ({int(cef_valid_test_mask.sum())} samples)"
        )

    else:  # true_positive_only
        hemo_pos_train_mask = (
            y_hemo_gate_train.notna()
            & (
                y_hemo_gate_train.astype(str)
                != args.etiology_gate_negative_label
            )
        )
        hemo_pos_test_mask = (
            y_hemo_gate_test.notna()
            & (
                y_hemo_gate_test.astype(str)
                != args.etiology_gate_negative_label
            )
        )

        hemo_pos_train_mask = hemo_pos_train_mask & l3_focus_train_mask
        hemo_pos_test_mask = hemo_pos_test_mask & l3_focus_test_mask

        cef_valid_train_mask = y_cef_train.notna() & hemo_pos_train_mask
        cef_valid_test_mask = y_cef_test.notna() & hemo_pos_test_mask

        print(
            f"  Level 3: training on true culture-positive rows "
            f"({int(cef_valid_train_mask.sum())} valid resistance targets)"
        )
        print(
            f"  Level 3: testing on true culture-positive rows "
            f"({int(cef_valid_test_mask.sum())} valid resistance targets)"
        )

    if not cef_valid_train_mask.any():
        raise ValueError(
            f"No Level-3 training rows remain in resistance mode "
            f"{resistance_mode!r} with a valid --cef-target."
        )

    if not cef_valid_test_mask.any():
        raise ValueError(
            f"No Level-3 test rows remain in resistance mode "
            f"{resistance_mode!r} with a valid --cef-target."
        )

    # Direct Level-3 resistance model (no L3 binary gate):
    # train/predict resistance target only on positive hemoculture rows.
    X3_train_view, X3_test_view = apply_feature_view(
        X_train, X_test,
        view_name=stage_feature_views["level3_resistance"],
        view_config=feature_view_config,
        stage_name="level3_resistance",
        output_dir=processing_dir,
    )
    X3_train_base = X3_train_view.loc[cef_valid_train_mask].copy()
    X3_test_base = X3_test_view.loc[cef_valid_test_mask].copy()
    X3_train_base, X3_test_base = apply_stage_correlation_filter(
        X3_train_base, X3_test_base,
        max_corr=args.max_corr,
        stage_name="level3_resistance",
        output_dir=processing_dir,
    )
    y3_train_raw = y_cef_train.loc[cef_valid_train_mask].astype(str)
    y3_test_raw = y_cef_test.loc[cef_valid_test_mask].astype(str)

    if y3_train_raw.empty:
        raise ValueError("No train rows available for direct Level-3 resistance modelling.")

    le_cef = LabelEncoder()
    le_cef.fit(y3_train_raw)
    cef_classes = [str(c) for c in le_cef.classes_]
    if "NEGATIVE" in cef_classes and len(cef_classes) == 2:
        # Explicitly define resistance as the positive class. Do not rely on
        # alphabetical LabelEncoder ordering for a clinical recall target.
        cef_positive_label = next(c for c in cef_classes if c != "NEGATIVE")
        cef_label_map = {"NEGATIVE": 0, cef_positive_label: 1}
        y3_train_enc = y3_train_raw.map(cef_label_map).astype(int)
        y3_train_enc.name = "cef_enc"
    else:
        y3_train_enc = pd.Series(
            le_cef.transform(y3_train_raw), index=y3_train_raw.index, name="cef_enc"
        )
        cef_positive_label = cef_classes[-1] if len(cef_classes) == 2 else None

    test_seen_mask = y3_test_raw.isin(le_cef.classes_)
    X3_test_base = X3_test_base.loc[test_seen_mask].copy()
    y3_test_raw = y3_test_raw.loc[test_seen_mask]
    if len(cef_classes) == 2 and "NEGATIVE" in cef_classes:
        y3_test_enc = y3_test_raw.map(cef_label_map).astype(int)
        y3_test_enc.name = "cef_enc"
    else:
        y3_test_enc = pd.Series(
            le_cef.transform(y3_test_raw), index=y3_test_raw.index, name="cef_enc"
        )

    if X3_test_base.empty:
        raise ValueError("No test rows remain for Level-3 after filtering labels unseen in training.")

    l3_target_names = [str(c) for c in le_cef.classes_]
    is_l3_binary = len(le_cef.classes_) == 2
    print(f"  Direct Level-3 classes: {l3_target_names}")
    print(f"  L3 train rows: {len(X3_train_base)}  |  test rows: {len(X3_test_base)}")

    rank_model_l3 = _build_ranking_model(args.model_type, y3_train_enc, args.random_state)
    if args.skip_rfecv:
        print("  Skipping RFECV for Level 3 â€“ using all features.")
        l3_shap_feats = X3_train_base.columns.tolist()
        l3_rfecv_history = {}
    else:
        print("  Selecting Level 3 features by SHAP importance â€¦")
        l3_shap_feats, l3_rfecv_history = shap_rfecv(
            rank_model_l3, X3_train_base, y3_train_enc, min_features=1, max_features=args.max_features, scoring="pr_auc",
            output_csv_path=output_dir / "processing" / "l3_rfecv_features.csv",
        )
    l3_features = cap_features(
        l3_shap_feats, X3_train_base, y3_train_enc,
        args.max_features, args.random_state, args.model_type, rank_model=rank_model_l3
    )
    print(f"  Level-3 SHAP selection kept {len(l3_features)} features.")

    scaler_l3 = MinMaxScaler()
    X3_train_scaled = pd.DataFrame(
        scaler_l3.fit_transform(X3_train_base[l3_features]),
        columns=l3_features, index=X3_train_base.index,
    )
    X3_test_scaled = pd.DataFrame(
        scaler_l3.transform(X3_test_base[l3_features]),
        columns=l3_features, index=X3_test_base.index,
    )

    sw_l3 = compute_balanced_sample_weight(y3_train_enc, w_train.reindex(y3_train_enc.index))
    if is_l3_binary:
        l3_params, l3_threshold, l3_study = _optimise_binary(
            X=X3_train_scaled, y=y3_train_enc,
            n_splits=args.cv_splits,
            n_trials=args.binary_trials,
            random_state=args.random_state,
            sample_weight=sw_l3,
            model_type=args.model_type,
            study_name=_study_name("l3_direct_bin")
        )
        l3_optuna_threshold = l3_threshold
        l3_calibrated_oof = _generate_stratified_calibrated_oof_binary(
            X=X3_train_scaled,
            y=y3_train_enc,
            best_params=l3_params,
            model_type=args.model_type,
            n_splits=args.cv_splits,
            random_state=args.random_state,
            sample_weight=sw_l3,
            method="isotonic",
        )
        l3_cef_recall_target = recall_targets["level3_cef"]
        if l3_cef_recall_target is not None:
            l3_threshold = _find_threshold_for_positive_recall(
                y3_train_enc, l3_calibrated_oof, target_recall=l3_cef_recall_target
            )
            l3_threshold_strategy = f"positive_cef_recall_{l3_cef_recall_target:.3f}"
        else:
            l3_threshold, l3_threshold_strategy = _select_binary_threshold(
                y3_train_enc, l3_calibrated_oof,
                recall_at_specificity=recall_at_specificity,
            )
        l3_base = build_binary_model(args.model_type, l3_params.copy())
    else:
        l3_params, l3_study = _optimise_multiclass(
            X=X3_train_scaled, y=y3_train_enc,
            n_splits=args.cv_splits,
            n_trials=args.binary_trials,
            random_state=args.random_state,
            sample_weight=sw_l3,
            model_type=args.model_type,
            num_classes=len(le_cef.classes_),
            study_name=_study_name("l3_direct_multi")
        )
        l3_threshold = None
        l3_base = build_multiclass_model(args.model_type, l3_params.copy(), len(le_cef.classes_))

    l3_model = _fit_stratified_calibrated_ensemble(
        l3_base, X3_train_scaled, y3_train_enc,
        n_splits=min(5, args.cv_splits), random_state=args.random_state,
        method="isotonic", sample_weight=sw_l3,
    )
    from .result_artifacts import export_legacy_estimator
    export_legacy_estimator(l3_model, X3_train_scaled, l3_dir)

    # Save SHAP values for Level 3 cefalosporin model
    if not skip_shap_values:
        save_shap_artifacts(
            model=l3_model,
            X_train=X3_train_scaled,
            X_test=X3_test_scaled,
            feature_names=l3_features,
            explain_size=len(X3_test_scaled),
            output_dir=l3_dir / "shap",
            stage_name="level3_cefalosporina",
            class_names=l3_target_names,
            random_state=args.random_state,
        )
    l3_test_proba = l3_model.predict_proba(X3_test_scaled)
    if is_l3_binary:
        l3_test_pred = (l3_test_proba[:, 1] >= l3_threshold).astype(int)
    else:
        l3_test_pred = np.argmax(l3_test_proba, axis=1)

    l3_f1 = f1_score(y3_test_enc, l3_test_pred, average="macro", zero_division=0)
    l3_precision = precision_score(y3_test_enc, l3_test_pred, average="macro", zero_division=0)
    l3_recall = recall_score(y3_test_enc, l3_test_pred, pos_label=1, zero_division=0) if is_l3_binary else recall_score(y3_test_enc, l3_test_pred, average="macro", zero_division=0)
    l3_pr_auc: Optional[float] = None
    l3_auc: Optional[float] = None
    if y3_test_enc.nunique() > 1:
        if is_l3_binary:
            l3_auc = float(roc_auc_score(y3_test_enc, l3_test_proba[:, 1]))
            l3_pr_auc = float(average_precision_score(y3_test_enc, l3_test_proba[:, 1]))
        else:
            l3_auc = float(roc_auc_score(y3_test_enc, l3_test_proba, multi_class="ovr", average="macro"))
            l3_pr_auc = float(average_precision_score(
                label_binarize(y3_test_enc, classes=np.arange(len(le_cef.classes_))),
                l3_test_proba,
                average="macro"
            ))

    if is_l3_binary:
        print(
            f"  Level 3 cefalosporin POSITIVE recall: {l3_recall:.3f} "
            f"(positive class: {cef_positive_label!r})"
        )

    l3_report = classification_report(
        y3_test_enc, l3_test_pred,
        target_names=l3_target_names,
        zero_division=0,
    )
    l3_summary_payload = {
        "mode": "direct_binary" if is_l3_binary else "direct_multiclass",
        "resistance_mode": resistance_mode,
        "target": args.cef_target,
        "classes": l3_target_names,
        "params": l3_params,
        "threshold": l3_threshold,
        "threshold_strategy": l3_threshold_strategy if is_l3_binary else "multiclass_argmax",
        "positive_recall_target": recall_targets["level3_cef"] if is_l3_binary else None,
        "positive_label": cef_positive_label if is_l3_binary else None,
        "macro_f1": l3_f1,
        "roc_auc": l3_auc,
        "pr_auc": l3_pr_auc,
        "precision": l3_precision,
        "recall_positive": l3_recall,
        "recall_macro": recall_score(y3_test_enc, l3_test_pred, average="macro", zero_division=0),
        "features": l3_features,
        "shaprfecv_features": l3_shap_feats,
        "hemo_positive_filter": resistance_mode != "direct",
    }
    if resistance_gate_summary is not None:
        l3_summary_payload["resistance_gate"] = resistance_gate_summary
    (l3_dir / "summary.json").write_text(json.dumps(l3_summary_payload, indent=2))
    l3_study.trials_dataframe().to_csv(l3_dir / "optuna_trials.csv", index=False)

    l3_pred_df = pd.DataFrame(index=X3_test_scaled.index)
    l3_pred_df["true"] = y3_test_enc.values
    l3_pred_df["true_label"] = [l3_target_names[x] for x in y3_test_enc.values]
    l3_pred_df["pred"] = l3_test_pred
    l3_pred_df["pred_label"] = [l3_target_names[x] for x in l3_test_pred]
    if is_l3_binary:
        l3_pred_df["proba_positive"] = l3_test_proba[:, 1]
    else:
        for idx, class_name in enumerate(l3_target_names):
            l3_pred_df[f"proba_{class_name}"] = l3_test_proba[:, idx]

    l3_pred_df = metadata_df.reindex(l3_pred_df.index).join(l3_pred_df)

    # For binary Level-3, add error/margin columns matching predictions_stage1 format
    if is_l3_binary:
        l3_pred_df["error_type"] = np.select(
            [
                (l3_pred_df["true"] == 0) & (l3_pred_df["pred"] == 0),
                (l3_pred_df["true"] == 0) & (l3_pred_df["pred"] == 1),
                (l3_pred_df["true"] == 1) & (l3_pred_df["pred"] == 0),
                (l3_pred_df["true"] == 1) & (l3_pred_df["pred"] == 1),
            ],
            ["TN", "FP", "FN", "TP"],
            default="NA",
        )
        l3_pred_df["margin_from_threshold"] = l3_pred_df["proba_positive"] - float(l3_threshold)
        l3_pred_df["abs_margin_from_threshold"] = l3_pred_df["margin_from_threshold"].abs()

    l3_pred_df.to_csv(l3_dir / "predictions.csv", index_label="row_index")

    l3_confusion = confusion_matrix(
        y3_test_enc, l3_test_pred, labels=np.arange(len(l3_target_names))
    ).tolist()
    l3_pred_counts = l3_pred_df["pred_label"].value_counts().to_dict()
    l3_true_counts = l3_pred_df["true_label"].value_counts().to_dict()
    l3_report_text = _format_report_with_confusion(
        title="Level 3 Target Report",
        report_label="Target",
        report=l3_report,
        confusion=l3_confusion,
        predicted_counts=l3_pred_counts,
        actual_counts=l3_true_counts,
        binary_labels=(l3_target_names[0], l3_target_names[1]) if is_l3_binary else None,
    )
    (l3_dir / f"report_{args.cef_target}.txt").write_text(l3_report_text)


    all_summaries["level3_cefalosporina"] = {
        "mode": "direct_binary" if is_l3_binary else "direct_multiclass",
        "resistance_mode": resistance_mode,
        "target": args.cef_target,
        "macro_f1": l3_f1,
        "roc_auc": l3_auc,
        "pr_auc": l3_pr_auc,
        "precision": l3_precision,
        "recall_positive": l3_recall,
        "recall_macro": recall_score(y3_test_enc, l3_test_pred, average="macro", zero_division=0),
        "classes": l3_target_names,
        "threshold": l3_threshold,
        "predicted_counts": l3_pred_counts,
        "actual_counts": l3_true_counts,
        "confusion_matrix": l3_confusion,
    }
    if resistance_gate_summary is not None:
        all_summaries["level3_cefalosporina"]["resistance_gate"] = (
            resistance_gate_summary
        )

    all_summaries["l1_rfecv_scores"] = l1_rfecv_history
    all_summaries["l2_rfecv_scores"] = l2_rfecv_history
    all_summaries["l3_rfecv_scores"] = l3_rfecv_history

    # End-to-end cascade accounting is meaningful only when Level 3 uses a
    # predicted culture-positive gate, either reused from Level 2 or trained
    # independently for resistance.
    if resistance_mode in {"gated", "resistance_gate"}:
        if cascade_gate_test_pred is None or cascade_y_gate_test is None:
            raise RuntimeError(
                "Internal error: gate-based Level 3 mode did not populate "
                "cascade gate predictions."
            )

        gate_eval_index = cascade_y_gate_test.index
        true_gate_positive = cascade_y_gate_test.reindex(gate_eval_index).eq(1)
        predicted_gate_positive = (
            cascade_gate_test_pred.reindex(gate_eval_index).eq(1)
        )
        cef_available = y_cef_test.reindex(gate_eval_index).notna()
        resistant_label = None
        resistant_detected_overall = None
        resistant_total_overall = None

        if is_l3_binary and len(l3_target_names) == 2:
            resistant_label = l3_target_names[1]
            true_resistant = (
                y_cef_test.reindex(gate_eval_index)
                .astype(str)
                .eq(resistant_label)
                & cef_available
            )
            predicted_resistant = pd.Series(False, index=gate_eval_index)
            predicted_resistant.loc[l3_pred_df.index] = (
                l3_pred_df["pred"].eq(1).values
            )
            resistant_detected_overall = int(
                (true_resistant & predicted_resistant).sum()
            )
            resistant_total_overall = int(true_resistant.sum())

        all_summaries["end_to_end_cascade"] = {
            "mode": resistance_mode,
            "gate_mode": cascade_gate_mode,
            "gate_evaluable_admissions": int(len(gate_eval_index)),
            "true_gate_positive": int(true_gate_positive.sum()),
            "predicted_gate_positive": int(predicted_gate_positive.sum()),
            "true_gate_positive_lost": int(
                (true_gate_positive & ~predicted_gate_positive).sum()
            ),
            "gate_false_positives": int(
                (~true_gate_positive & predicted_gate_positive).sum()
            ),
            "resistance_reference_available_after_gate": int(
                (predicted_gate_positive & cef_available).sum()
            ),
            "resistant_label": resistant_label,
            "resistant_cases_detected_end_to_end": resistant_detected_overall,
            "resistant_cases_total_with_reference": resistant_total_overall,
            "end_to_end_resistant_recall": (
                resistant_detected_overall / resistant_total_overall
                if resistant_total_overall not in (None, 0)
                else None
            ),
        }
    else:
        all_summaries["end_to_end_cascade"] = {
            "mode": resistance_mode,
            "skipped": True,
            "reason": (
                "End-to-end gate cascade metrics are not applicable because "
                "Level 3 resistance did not use predicted gate-positive rows."
            ),
        }

    # ------------------------------------------------------------------
    # Aggregate summary
    # ------------------------------------------------------------------
    (output_dir / "aggregate_summary.json").write_text(
        json.dumps(all_summaries, indent=2)
    )

    final_report = {
        "level1_sepsis": all_summaries.get("level1_sepsis"),
        "level2_etiology": all_summaries.get("level2_etiology"),
        "level3_cefalosporina": all_summaries.get("level3_cefalosporina"),
    }
    (output_dir / "final_report.json").write_text(json.dumps(final_report, indent=2))

    print("\n" + "=" * 60)
    print("COMPLETED.  Results saved in:", output_dir)


# ---------------------------------------------------------------------------
# Benchmark-derived training
# ---------------------------------------------------------------------------

def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _package_versions() -> dict[str, str | None]:
    packages = ("scikit-learn", "pandas", "numpy", "catboost", "joblib")
    found = {}
    for package in packages:
        try:
            found[package] = version(package)
        except PackageNotFoundError:
            found[package] = None
    return found


def _one_named(items, name: str, kind: str):
    matches = [item for item in items if item.name == name]
    if len(matches) != 1:
        raise ValueError(f"Expected exactly one {kind} named {name!r}; found {len(matches)}")
    return matches[0]


def _resolve_job(config, run: dict) -> BenchmarkJob:
    policy_name = run["feature_policy"]
    missing_name = run.get("missing_data_policy") or ""
    if policy_name not in config.feature_policies:
        raise ValueError(f"Unknown benchmark feature policy {policy_name!r}")
    job = BenchmarkJob(
        index=-1,
        target=_one_named(config.targets, run["target"], "target"),
        model_name=run["model"],
        feature_policy=config.feature_policies[policy_name],
        feature_view=_one_named(config.feature_views, run["feature_view"], "view"),
        feature_set=_one_named(config.feature_sets, run["feature_set"], "feature set"),
        missing_data_policy=(
            _one_named(config.missing_data_policies, missing_name, "missing-data policy")
            if missing_name else None
        ),
    )
    if job.model_name not in config.models:
        raise ValueError(f"Model {job.model_name!r} is absent from the benchmark config")
    expected_policy = config.model_feature_policies.get(job.model_name, "default")
    if job.feature_policy.name != expected_policy:
        raise ValueError(f"Feature policy mismatch for {job.model_name}: {policy_name} != {expected_policy}")
    if job.missing_data_policy and job.missing_data_policy.compatible_models:
        if job.model_name not in job.missing_data_policy.compatible_models:
            raise ValueError(f"Missing-data policy is incompatible with {job.model_name}")
    if job.slug != run["job_slug"]:
        raise ValueError(f"Manifest job slug mismatch: {job.slug} != {run['job_slug']}")
    return job


def train_from_benchmark_manifest(
    manifest_path: Path,
    output_dir: Path,
    stages: list[str] | None = None,
) -> list[Path]:
    manifest_path = manifest_path.resolve()
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("version") != 1 or manifest.get("training_mode") != "benchmark_full_refit":
        raise ValueError("Unsupported benchmark full-training manifest")
    config_path = Path(manifest["benchmark_config"])
    if _sha256(config_path) != manifest["benchmark_config_sha256"]:
        raise ValueError("Benchmark config changed since selection; re-export the manifest")
    config = load_config(config_path)
    data_path = _resolve_existing_config_path(config, config.raw["data"]["path"])
    requested = stages or list(manifest["runs"])
    unknown = set(requested) - set(manifest["runs"])
    if unknown:
        raise ValueError(f"Unknown stage(s): {sorted(unknown)}")
    if len(requested) != len(set(requested)):
        raise ValueError("Duplicate stage requested")
    if any(not stage or not stage.replace("_", "").isalnum() for stage in requested):
        raise ValueError("Stage names must contain only letters, digits, and underscores")
    output_dir = output_dir.resolve()
    existing = [str(output_dir / stage) for stage in requested if (output_dir / stage).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite trained stage(s): {existing}")
    output_dir.mkdir(parents=True, exist_ok=True)
    # Full-refit selector caches belong with the refit, not in the benchmark's
    # historical evaluation output directory. This changes only cache location.
    config.raw["output_dir"] = str(output_dir)

    written = []
    for stage in requested:
        run = manifest["runs"][stage]
        # Older benchmark_full_refit manifests also represent final
        # 03-TRAINING artifacts, so apply the same calibration guarantee as
        # benchmark_training manifests. The benchmark results themselves are
        # unchanged.
        job = _force_full_training_calibration(_resolve_job(config, run), config.split.cv_splits)
        split_data = _prepare_job_data(config, job)
        X, y = split_data["X"], split_data["y"]
        sample_weight = split_data["sample_weight"]
        if y.nunique() < 2:
            raise ValueError(f"{stage} has fewer than two target classes")
        pipeline = build_pipeline_contract(
            config, job, X, model_params=run.get("model_params") or {}
        ).pipeline
        fit_params = {"model__sample_weight": sample_weight} if sample_weight is not None else {}
        print(f"Training {stage}: {job.slug} on {len(X)} rows / {X.shape[1]} raw features", flush=True)
        pipeline.fit(X, y, **fit_params)
        try:
            model_features = [str(value) for value in pipeline[:-1].get_feature_names_out()]
        except (AttributeError, NotImplementedError):
            model_features = []
        metadata = {
            "stage": stage,
            "job_slug": job.slug,
            "target": job.target.name,
            "task_type": job.target.task_type,
            "positive_label": job.target.positive_label,
            "classes": [str(value) for value in pipeline.classes_],
            "training_rows": int(len(X)),
            "class_counts": {str(key): int(value) for key, value in y.value_counts().items()},
            "input_features": list(X.columns),
            "model_features": model_features,
            "feature_policy": job.feature_policy.name,
            "calibration": asdict(job.feature_policy.calibration),
            "feature_view": job.feature_view.name,
            "feature_set": job.feature_set.name,
            "missing_data_policy": (
                job.missing_data_policy.name if job.missing_data_policy else None
            ),
            "iqr_outlier_handling": job.feature_policy.iqr_outlier_handling,
            "iqr_multiplier": job.feature_policy.iqr_multiplier,
            "model_params": run.get("model_params") or {},
            "selection_validation_average_precision": run["validation_average_precision"],
            "selection_test_average_precision": run["test_average_precision"],
            "benchmark_config": str(config_path),
            "benchmark_config_sha256": manifest["benchmark_config_sha256"],
            "manifest": str(manifest_path),
            "manifest_sha256": _sha256(manifest_path),
            "data_path": str(data_path),
            "data_sha256": _sha256(data_path),
            "package_versions": _package_versions(),
            "evaluation_note": "Full-data refit; selection test scores are historical, not refit scores.",
        }
        with TemporaryDirectory(prefix=f".{stage}-", dir=output_dir) as temp_name:
            temporary = Path(temp_name)
            joblib.dump(pipeline, temporary / "pipeline.joblib")
            (temporary / "metadata.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            # A temporary directory cannot be renamed while its context manager
            # is active on some filesystems, so copy into an explicitly new dir.
            final = output_dir / stage
            final.mkdir()
            (temporary / "pipeline.joblib").replace(final / "pipeline.joblib")
            (temporary / "metadata.json").replace(final / "metadata.json")
        written.append(final)
        print(f"Saved {final}", flush=True)
    return written


def _force_full_training_calibration(job, cv_splits: int):
    """Enable probability calibration for models exported by 03-TRAINING.

    Calibration remains a benchmark candidate attribute in 02-ML_BENCHMARK.
    Final full-training artifacts, however, are probability-producing models,
    so they should all expose calibrated probabilities.  The calibration
    wrapper is fitted inside the training pipeline's CV folds and therefore
    does not use the held-out evaluation cohort.
    """
    calibration = replace(
        job.feature_policy.calibration,
        enabled=True,
        method="sigmoid",
        cv=max(2, min(5, int(cv_splits))),
        ensemble=True,
    )
    return replace(
        job,
        feature_policy=replace(job.feature_policy, calibration=calibration),
    )


def _apply_training_overrides(config, job, run, args):
    # CV is a full-training setting, regardless of whether RFECV itself was
    # selected in the benchmark or requested through a manifest override.
    config.split = replace(config.split, random_state=args.random_state,
                           test_size=args.test_size, cv_splits=args.cv_splits)
    config.tuning = replace(config.tuning, cv_splits=args.cv_splits)
    config.feature_selection = replace(config.feature_selection,
        shap_rfecv=replace(config.feature_selection.shap_rfecv, cv_splits=args.cv_splits))
    overrides = run.get("training_overrides", {})
    if overrides.get("original_feature_map") is not None:
        config.raw["production_original_feature_map"] = overrides["original_feature_map"]
    if overrides.get("feature_selection") == "all":
        job = replace(job, feature_set=replace(job.feature_set, strategy="none", max_features=None))
    if overrides.get("feature_selection") == "shap_rfecv":
        if args.skip_rfecv:
            raise ValueError("This exported configuration requires SHAP RFECV")
        cap = overrides.get("max_features", job.feature_set.max_features or args.max_features)
        if cap is not None and (isinstance(cap, bool) or not isinstance(cap, int) or cap < 1):
            raise ValueError("training_overrides.max_features must be a positive integer or null")
        job = replace(job, feature_set=replace(job.feature_set, strategy="shap_rfecv",
                                               max_features=cap, selector="shap"))
        config.feature_selection = replace(config.feature_selection,
            shap_rfecv=replace(config.feature_selection.shap_rfecv,
                cv_splits=args.cv_splits, min_features_to_select=overrides.get("min_features_to_select", 1),
                max_selector_rows=None))
    # Benchmark calibration is a model-selection dimension in 02-ML_BENCHMARK,
    # but final probability-producing models in 03-TRAINING must be calibrated
    # regardless of whether the selected benchmark candidate was calibrated.
    # This override is deliberately applied only while loading a full-training
    # manifest; it does not alter benchmark scores or candidate selection.
    if getattr(args, "benchmark_training", False):
        job = _force_full_training_calibration(job, args.cv_splits)
    return job


def load_benchmark_selection(args, stage):
    """Resolve one stage without using the legacy global model/view settings.

    Each call loads its own configuration so stage-specific training overrides
    cannot mutate the other stage's preprocessing or feature selector.
    """
    manifest_path = Path(args.benchmark_runs).resolve()
    manifest = yaml.safe_load(manifest_path.read_text())
    if manifest.get("version") != 1 or manifest.get("training_mode") not in {
        "benchmark_modelling", "benchmark_full_refit",
    }:
        raise ValueError("Unsupported benchmark manifest")
    if stage not in manifest.get("runs", {}):
        raise ValueError(f"Unknown benchmark selection: {stage!r}")
    run = manifest["runs"][stage]
    config_path = Path(manifest["benchmark_config"])
    if not config_path.is_absolute():
        config_path = manifest_path.parent / config_path
    if _sha256(config_path) != manifest["benchmark_config_sha256"]:
        raise ValueError("Benchmark config changed since selection; re-export the manifest")
    config = load_config(config_path)
    data_path = _resolve_existing_config_path(config, config.raw["data"]["path"])
    if _sha256(data_path) != _sha256(Path(args.database_file)):
        raise ValueError("Training must use the benchmark input data")
    if config.raw["data"].get("weight_column") != args.weight_column:
        raise ValueError("Training and benchmark weight columns differ")
    job = _resolve_job(config, run)
    if run.get("task_type", job.target.task_type) != job.target.task_type:
        raise ValueError(f"{stage}: selected task type does not match benchmark target")
    job = _apply_training_overrides(config, job, run, args)
    config.raw["output_dir"] = str(Path(args.output_dir).resolve())
    return manifest_path, manifest, config, job, run, data_path


def resolved_training_contract(config, job, run):
    """Make the actual stage configuration reviewable beside its fitted model."""
    return {
        "source_job_slug": run["job_slug"], "model": job.model_name,
        "target": asdict(job.target), "feature_view": asdict(job.feature_view),
        "feature_policy": asdict(job.feature_policy),
        "feature_set": asdict(job.feature_set),
        "missing_data_policy": asdict(job.missing_data_policy) if job.missing_data_policy else None,
        "rfecv": asdict(config.feature_selection.shap_rfecv),
        "split": asdict(config.split), "initial_model_params": dict(run.get("model_params") or {}),
        "training_overrides": run.get("training_overrides", {}),
    }


def prepare_benchmark_training(args, index):
    """Keep the legacy patient split, but use the exact benchmark predictors."""
    manifest_path, manifest, config, job, run, data_path = load_benchmark_selection(
        args, args.benchmark_stage[0])
    if run["target"] != args.sepsis_target or run["target"] != "sepsis":
        raise ValueError("The legacy split adapter supports sepsis; use endpoint/staged training for other targets")
    prepared = _prepare_job_data(config, job)
    if set(prepared["X"].index) != set(index):
        raise ValueError("Benchmark and legacy eligible patients differ; align cohort filters before comparison")
    provenance = {
        "workflow": "modelling", "selection": run,
        "training_feature_set": asdict(job.feature_set),
        "training_rfecv": asdict(config.feature_selection.shap_rfecv),
        "benchmark_config_sha256": manifest["benchmark_config_sha256"],
        "manifest_sha256": _sha256(manifest_path), "data_sha256": _sha256(data_path),
        "test_size": args.test_size, "random_state": args.random_state,
        "cv_splits": args.cv_splits,
        "evaluation_note": "Same patient split as legacy modelling; benchmark selection used this dataset, so this is not independent external validation.",
    }
    return config, job, run, prepared["X"].loc[index], provenance


def fit_benchmark_level1(args, context, X_train, y_train, weights, output_dir):
    """Tune and fit fresh pipelines, fitting all preprocessing within each fold."""

    config, job, run, _, provenance = context
    folds = list(_make_stratified_cv(y_train, args.cv_splits, args.random_state).split(X_train, y_train))
    spec = get_model_registry()[job.model_name]
    contract = resolved_training_contract(config, job, run)
    provenance["training_contract"] = contract
    provenance["effective_cv_splits"] = len(folds)
    fold_assignment = pd.Series(-1, index=X_train.index, dtype="int64", name="validation_fold")
    for fold, (_, valid) in enumerate(folds, 1):
        fold_assignment.iloc[valid] = fold
    fold_assignment.to_csv(output_dir / "cv_assignments.csv", index_label="row_index")

    def pipeline(params):
        return build_pipeline_contract(config, job, X_train, model_params=params).pipeline

    def oof(params):
        multiclass = job.target.task_type == "multiclass"
        probabilities = np.empty((len(y_train), y_train.nunique()) if multiclass else len(y_train), dtype=float)
        scores = []
        for train, valid in folds:
            model = pipeline(params)
            fit_params = {"model__sample_weight": weights.iloc[train]} if weights is not None else {}
            model.fit(X_train.iloc[train], y_train.iloc[train], **fit_params)
            p = model.predict_proba(X_train.iloc[valid])
            if multiclass:
                truth = np.eye(y_train.nunique())[y_train.iloc[valid].to_numpy()]
                scores.append(average_precision_score(truth, p, average="macro"))
            else:
                p = p[:, 1]
                scores.append(average_precision_score(y_train.iloc[valid], p))
            probabilities[valid] = p
        return probabilities, float(np.mean(scores))

    params = dict(run.get("model_params") or {})
    study = None
    if not args.skip_optuna and spec.suggest_params is not None:
        # Isolate studies from both legacy tuning and changes to the selected contract.
        signature = hashlib.sha256(json.dumps({
            "provenance": provenance, "index": X_train.index.tolist(),
            "pipeline_version": "benchmark_modelling_v3",
        }, sort_keys=True).encode()).hexdigest()[:16]
        study = optuna.create_study(
            direction="maximize", storage=args.optuna_storage or None,
            study_name=f"{args.optuna_study_prefix}_benchmark_{signature}",
            load_if_exists=args.optuna_load_if_exists,
            sampler=optuna.samplers.TPESampler(seed=args.random_state),
        )
        if params and not study.trials:
            study.enqueue_trial(params)

        def objective(trial):
            candidate = dict(params)
            candidate.update(spec.suggest_params(trial, job.target.task_type))
            return oof(candidate)[1]

        completed = sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
        remaining = max(0, args.binary_trials - completed)
        if remaining:
            study.optimize(objective, n_trials=remaining)
        params.update(study.best_params)
    probabilities, cv_ap = oof(params)
    model = pipeline(params)
    fit_params = {"model__sample_weight": weights} if weights is not None else {}
    model.fit(X_train, y_train, **fit_params)
    # Keep common fitted-estimator parameters discoverable on the calibration
    # wrapper for backwards-compatible artifact inspection.  Newer sklearn
    # versions expose these only on calibrated_classifiers_[0].estimator.
    estimator = model[-1]
    if hasattr(estimator, "calibrated_classifiers_"):
        base = estimator.calibrated_classifiers_[0].estimator
        for name, value in base.get_params(deep=False).items():
            if not hasattr(estimator, name):
                setattr(estimator, name, value)
    from mepram.ml_benchmark.runner import _shap_rfecv_history, _shap_rfecv_selected_features
    selector = model.named_steps["feature_selection"]
    _shap_rfecv_history(selector).to_csv(output_dir / "rfecv_history.csv", index=False)
    _shap_rfecv_selected_features(selector).to_csv(output_dir / "selected_features.csv", index=False)
    joblib.dump(model, output_dir / "pipeline.joblib")
    from .result_artifacts import export_feature_ranking
    export_feature_ranking(model[-1], list(model[:-1].get_feature_names_out()), output_dir)
    contract["fitted_model_params"] = params
    contract["input_features"] = list(X_train.columns)
    contract["transformed_features"] = list(model[:-1].get_feature_names_out())
    if hasattr(selector, "model_feature_map_"):
        mapping = selector.model_feature_map_
        selected_map = {f: mapping[f] for f in contract["transformed_features"]}
        originals = sorted(set().union(*(set(v) for v in selected_map.values())))
        contract["original_features"] = originals
        contract["feature_budget_unit"] = "original"
        contract["actual_selector"] = (
            "original_group_shap" if selector.max_features is not None
            else "shap_rfecv" if selector.strategy == "shap_rfecv" else "all"
        )
        (output_dir / "feature_map.json").write_text(json.dumps({
            "version": 1, "transformed_to_original": selected_map,
            "original_to_transformed": {o: [f for f, roots in selected_map.items() if o in roots] for o in originals},
            "original_ranking": getattr(selector, "original_ranking_", []),
            "required_api_inputs": contract["input_features"],
        }, indent=2))
    contract["effective_cv_splits"] = len(folds)
    (output_dir / "resolved_contract.json").write_text(json.dumps(contract, indent=2))
    oof_frame = pd.DataFrame({"true": y_train})
    if probabilities.ndim == 1:
        oof_frame["proba"] = probabilities
    else:
        for i in range(probabilities.shape[1]):
            oof_frame[f"proba_{i}"] = probabilities[:, i]
    oof_frame.to_csv(output_dir / "oof_predictions.csv", index_label="row_index")
    provenance.update({"params": params, "cv_average_precision": cv_ap,
                       "training_rows": len(X_train), "input_features": list(X_train.columns)})
    (output_dir / "benchmark_provenance.json").write_text(json.dumps(provenance, indent=2))
    return model, params, probabilities, study


def benchmark_shap_inputs(model, X_train, X_test):
    """Explain the fitted estimator in its train-fitted transformed feature space."""
    names = list(model[:-1].get_feature_names_out())
    train = pd.DataFrame(model[:-1].transform(X_train), index=X_train.index, columns=names)
    test = pd.DataFrame(model[:-1].transform(X_test), index=X_test.index, columns=names)
    estimator = model[-1]
    if hasattr(estimator, "calibrated_classifiers_"):
        estimator = estimator.calibrated_classifiers_[0].estimator
    if hasattr(estimator, "model_"):
        estimator = estimator.model_
    return estimator, train, test, names





def train_benchmark_endpoint(args, *, routing=None):
    """Full training for an independent binary or multiclass benchmark target.

    Sepsis retains run_training for direct comparison with legacy sepsis runs.
    Other endpoints use their benchmark label transformations and eligible cohort.
    """
    from sklearn.metrics import classification_report
    from .shap_utils import save_shap_artifacts
    from mepram.ml_benchmark.runner import (
        _split_train_test, _aggregate_metrics, _shap_rfecv_history,
        _shap_rfecv_selected_features,
    )

    manifest_path, manifest, config, job, run, data_path = load_benchmark_selection(
        args, args.benchmark_stage[0])
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    prepared = _prepare_job_data(config, job)
    if getattr(args, "benchmark_gate_stage", None) and not config.split.shared_across_jobs:
        raise ValueError("Staged training requires split.shared_across_jobs for consistent patient holdouts")
    # Keep the benchmark patient/group split for non-sepsis endpoints.
    split = _split_train_test(config, prepared)
    X_train, X_test = split["X_train"], split["X_test"]
    labels = list(split["classes"])
    if job.target.task_type == "binary" and job.target.positive_label is not None:
        positive = job.target.positive_label
        if positive not in labels:
            raise ValueError(f"Positive label {positive!r} absent from target {job.target.name}")
        labels = [label for label in labels if label != positive] + [positive]
    mapping = {label: i for i, label in enumerate(labels)}
    y_train = split["y_train"].map(mapping).astype(int)
    y_test = split["y_test"].map(mapping).astype(int)
    full_train_index = X_train.index
    weights = split["sample_weight_train"]
    evaluation_mask = pd.Series(True, index=X_test.index)
    if routing is not None:
        if not X_train.index.isin(routing["train"].index).all() or not X_test.index.isin(routing["test"].index).all():
            raise ValueError("Gate and endpoint cohorts do not align; endpoint patients must have gate labels")
        keep = routing["train"].reindex(X_train.index).astype(bool)
        X_train, y_train = X_train.loc[keep], y_train.loc[keep]
        weights = None if weights is None else weights.loc[keep]
        evaluation_mask = routing["test"].reindex(X_test.index).astype(bool)
        if y_train.nunique() < 2:
            raise ValueError("Stage-2 routed training cohort needs at least two target classes")
    provenance = {
        "workflow": "modelling", "selection": run,
        "training_feature_set": asdict(job.feature_set),
        "training_rfecv": asdict(config.feature_selection.shap_rfecv),
        "benchmark_config_sha256": manifest["benchmark_config_sha256"],
        "manifest_sha256": _sha256(manifest_path), "data_sha256": _sha256(data_path),
        "test_size": args.test_size, "random_state": args.random_state,
        "cv_splits": args.cv_splits, "classes": [str(x) for x in labels],
        "split_assignment": split["assignment"],
        "evaluation_note": "Benchmark selection used this dataset; this is not independent external validation.",
    }
    if routing is not None:
        provenance["routing"] = {"gate_stage": args.benchmark_gate_stage,
                                 "training_cohort": args.benchmark_stage2_cohort,
                                 "gate_threshold": routing["threshold"],
                                 "gate_selection": routing["selection"]}
    context = config, job, run, prepared["X"], provenance
    level = output / f"target_{job.target.name}"
    level.mkdir(exist_ok=True)
    # A well-performing gate can remove the negative class entirely from a
    # multiclass stage-2 cohort. Fit contiguous local labels and restore the
    # full endpoint class order for evaluation (including gate misses).
    training_classes = sorted(y_train.unique().tolist())
    local_mapping = {value: i for i, value in enumerate(training_classes)}
    provenance["training_classes"] = [str(labels[i]) for i in training_classes]
    model, params, oof, study = fit_benchmark_level1(
        args, context, X_train, y_train.map(local_mapping), weights, level)
    local_proba = model.predict_proba(X_test)
    proba = np.zeros((len(X_test), len(labels)))
    proba[:, training_classes] = local_proba
    threshold = None
    if job.target.task_type == "binary":
        recall_attribute = {
            "etiology": "l2_etiology_min_recall",
            "resistance": "l3_cef_min_recall",
        }.get(run.get("scope"))
        recall_target = (
            _get_target_recall(args, recall_attribute)
            if recall_attribute is not None
            else None
        )
        if recall_target is not None:
            threshold = _find_threshold_for_positive_recall(
                y_train, oof, target_recall=recall_target
            )
            strategy = f"positive_recall_{recall_target:.3f}"
        else:
            threshold, strategy = _select_binary_threshold(y_train, oof, recall_at_specificity=None)
        predictions = (proba[:, 1] >= threshold).astype(int)
    else:
        strategy = "argmax"
        predictions = proba.argmax(axis=1)
    metrics = _aggregate_metrics(y_true=y_test.loc[evaluation_mask],
                                 y_pred=predictions[evaluation_mask], proba=proba[evaluation_mask],
                                 classes=list(range(len(labels))),
                                 task_type=job.target.task_type,
                                 positive_label=1 if len(labels) == 2 else None) if evaluation_mask.any() else {}
    summary = {"target": job.target.name, "model": job.model_name, "params": params,
               "source_job_slug": run["job_slug"], "feature_view": job.feature_view.name,
               "feature_policy": job.feature_policy.name, "feature_set": asdict(job.feature_set),
               "missing_data_policy": job.missing_data_policy.name if job.missing_data_policy else None,
               "calibration": asdict(job.feature_policy.calibration),
               "cv_splits": args.cv_splits, "effective_cv_splits": provenance["effective_cv_splits"],
               "classes": [str(x) for x in labels], "threshold": threshold,
               "threshold_strategy": strategy, "metrics": metrics,
               "training_rows": len(X_train), "test_rows": int(evaluation_mask.sum()),
               "full_test_rows": len(X_test)}
    (level / "summary.json").write_text(json.dumps(summary, indent=2))
    (level / f"report_{job.target.name}.txt").write_text(classification_report(
        y_test.loc[evaluation_mask], predictions[evaluation_mask], labels=list(range(len(labels))),
        target_names=[str(x) for x in labels], zero_division=0))
    frame = pd.DataFrame({"true": split["y_test"],
                          "predicted": [labels[i] for i in predictions]}, index=X_test.index)
    for i, label in enumerate(labels):
        frame[f"proba_{label}"] = proba[:, i]
    if routing is not None:
        frame["gate_positive"] = evaluation_mask
    frame.to_csv(level / "predictions.csv", index_label="row_index")
    if study is not None:
        study.trials_dataframe().to_csv(level / "optuna_trials.csv", index=False)
    processing = output / "processing"
    processing.mkdir(exist_ok=True)
    assignments = pd.Series("train", index=full_train_index)
    assignments = pd.concat([assignments, pd.Series("test", index=X_test.index)])
    pd.DataFrame({"split": assignments, "patient_group": prepared["split_groups"]}).to_csv(
        processing / "patient_split.csv", index_label="row_index")
    selector = model.named_steps.get("feature_selection")
    if selector is not None:
        _shap_rfecv_history(selector).to_csv(processing / "rfecv_history.csv", index=False)
        _shap_rfecv_selected_features(selector).to_csv(processing / "selected_features.csv", index=False)
    if not getattr(args, "skip_shap_values", False):
        estimator, train, test, names = benchmark_shap_inputs(model, X_train, X_test)
        save_shap_artifacts(model=estimator, X_train=train, X_test=test, feature_names=names,
                            output_dir=level / "shap", stage_name=job.target.name,
                            class_names=[str(labels[i]) for i in training_classes], random_state=args.random_state)
    (output / "aggregate_summary.json").write_text(json.dumps({job.target.name: summary}, indent=2))
    (output / "final_report.json").write_text(json.dumps({"summary": summary, "provenance": provenance}, indent=2))

    from .prediction_models import export_prediction_model
    export_prediction_model(level, model)
    from .result_artifacts import prepare_run_artifacts
    prepare_run_artifacts(output)
    return {"summary": summary, "labels": labels, "test_proba": proba,
            "test_predictions": predictions, "y_test": y_test,
            "train_true": y_train, "train_oof": pd.Series(oof, index=X_train.index) if oof.ndim == 1 else None,
            "threshold": threshold, "selection": run}


def train_benchmark_staged(args, *, shared_gate=None):
    """Fit independent selected contracts with training-only gate routing.

    Etiology routes development rows with gate OOF predictions, matching the
    legacy staged cohort. Resistance trains on true infection positives.
    Both evaluate the fitted gate on the same held-out patient groups.
    """
    from copy import copy
    from mepram.ml_benchmark.runner import _aggregate_metrics

    # Resolve BOTH contracts before beginning expensive training. In particular,
    # an invalid stage-2 view/model must not leave a completed stage-1-only run.
    _, _, gate_config, gate_job, gate_run, _ = load_benchmark_selection(args, args.benchmark_gate_stage)
    _, _, endpoint_config, _, endpoint_run, _ = load_benchmark_selection(args, args.benchmark_stage[0])
    if not gate_config.split.shared_across_jobs or not endpoint_config.split.shared_across_jobs:
        raise ValueError("Staged training requires split.shared_across_jobs for consistent patient holdouts")
    if gate_job.target.task_type != "binary":
        raise ValueError("Stage 1 must be a binary gate")
    if gate_run["target"] == endpoint_run["target"]:
        raise ValueError("Gate and stage-2 targets must differ")
    output = Path(args.output_dir)
    gate_args = copy(args)
    gate_args.output_dir = output / "stage1"
    gate_args.benchmark_stage = [args.benchmark_gate_stage]
    gate_args.optuna_study_prefix = args.optuna_study_prefix + "_stage1"
    # Recall-constrained benchmark variants target the endpoint at stage 2;
    # do not accidentally apply the same target to the independently fitted
    # gate (which can share the etiology scope).
    gate_args.l2_etiology_min_recall = None
    gate_args.l3_cef_min_recall = None
    if shared_gate is None:
        gate = train_benchmark_endpoint(gate_args)
    else:
        # Production refits train one gate and reuse its fitted artifacts and OOF
        # routing for both endpoints, avoiding independently fitted gate copies.
        import shutil
        gate, source = shared_gate
        source = Path(source)
        saved = json.loads((source / f"target_{gate_run['target']}" / "resolved_contract.json").read_text())
        expected = resolved_training_contract(gate_config, gate_job, gate_run)
        if any(saved.get(key) != value for key, value in expected.items()):
            raise ValueError("Shared gate training contract differs from requested gate")
        shutil.copytree(source, gate_args.output_dir)
    gate_test = pd.Series(gate["test_proba"][:, 1], index=gate["y_test"].index)
    train_mask = (gate["train_true"] == 1 if args.benchmark_stage2_cohort == "true_gate_positive"
                  else gate["train_oof"] >= gate["threshold"])
    test_mask = gate_test >= gate["threshold"]
    endpoint_args = copy(args)
    endpoint_args.output_dir = output / "stage2"
    endpoint_args.optuna_study_prefix = args.optuna_study_prefix + "_stage2"
    endpoint = train_benchmark_endpoint(endpoint_args, routing={
        "train": train_mask, "test": test_mask, "threshold": gate["threshold"],
        "selection": gate_run,
    })
    labels = endpoint["labels"]
    negative = [i for i, label in enumerate(labels)
                if str(label) == str(args.benchmark_gate_negative_label)]
    if len(negative) != 1:
        raise ValueError(f"Gate-negative label {args.benchmark_gate_negative_label!r} absent from {labels}")
    negative = negative[0]
    index = endpoint["y_test"].index
    passed = test_mask.loc[index].to_numpy()
    # Hard routing matches the deployed cascade: gate-negative rows receive
    # the endpoint's negative class, rather than a stage-2 prediction.
    proba = endpoint["test_proba"].copy()
    proba[~passed] = 0
    proba[~passed, negative] = 1
    predictions = np.where(passed, endpoint["test_predictions"], negative)
    metrics = _aggregate_metrics(
        y_true=endpoint["y_test"], y_pred=predictions, proba=proba,
        classes=list(range(len(labels))), task_type=endpoint_run.get("task_type", "binary"),
        positive_label=1 if len(labels) == 2 else None,
    )
    frame = pd.DataFrame({"true": [labels[i] for i in endpoint["y_test"]],
                          "predicted": [labels[i] for i in predictions],
                          "gate_proba": gate_test.loc[index], "gate_positive": passed}, index=index)
    for i, label in enumerate(labels):
        frame[f"proba_{label}"] = proba[:, i]
    frame.to_csv(output / "cascade_predictions.csv", index_label="row_index")
    summary = {"mode": "staged", "stage1": gate["summary"], "stage2": endpoint["summary"],
               "cascade": {"metrics": metrics, "test_rows": len(index),
                           "gate_positive_rows": int(passed.sum()),
                           "negative_label": str(labels[negative])},
               "gate_stage": args.benchmark_gate_stage, "endpoint_stage": args.benchmark_stage[0],
               "stage2_training_cohort": args.benchmark_stage2_cohort,
               "evaluation_note": "Stage-2 metrics condition on the predicted gate; compare cascade metrics on the full endpoint holdout as well."}
    (output / "aggregate_summary.json").write_text(json.dumps(summary, indent=2))
    (output / "final_report.json").write_text(json.dumps(summary, indent=2))

    from .prediction_models import CascadeModel
    gate_model = joblib.load(output / "stage1" / f"target_{gate_run['target']}" / "model.joblib")
    endpoint_model = joblib.load(output / "stage2" / f"target_{endpoint_run['target']}" / "model.joblib")
    joblib.dump(CascadeModel(gate_model, endpoint_model, str(labels[negative])), output / "cascade_model.joblib")

    from .result_artifacts import prepare_run_artifacts
    prepare_run_artifacts(output)
    return gate
