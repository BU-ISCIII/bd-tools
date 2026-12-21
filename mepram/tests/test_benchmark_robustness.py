import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_benchmark.pipeline import build_preprocessor
from ml_benchmark.reporting import _ranking_table
from ml_benchmark.runner import _stable_test_assignment


def _preprocessor(method: str = "median"):
    return build_preprocessor(
        numeric_columns=["binary", "continuous", "sparse"],
        categorical_columns=["category"],
        categorical_handling="one_hot",
        scale="none",
        impute_numeric=method,
        impute_categorical="most_frequent",
        max_feature_missing_fraction=0.50,
        binary_imputation="most_frequent",
        add_missing_indicators=True,
        missing_indicator_threshold=0.20,
        knn_neighbors=2,
        knn_weights="distance",
    )


def _training_frame():
    return pd.DataFrame(
        {
            "binary": [0, 1, np.nan, 1, 0],
            "continuous": [1.0, 2.0, np.nan, 4.0, 5.0],
            "sparse": [np.nan, np.nan, 1.0, np.nan, np.nan],
            "category": ["a", "b", None, "a", "b"],
        }
    )


def test_missingness_filter_and_indicators_are_train_fitted() -> None:
    train = _training_frame()
    validation = train.copy()
    validation["continuous"] = np.nan

    fitted = _preprocessor().fit(train)
    transformed = fitted.transform(validation)

    assert fitted.dropped_high_missing_columns_ == ["sparse"]
    assert "continuous" in fitted.kept_numeric_columns_
    assert "continuous__missing" in transformed.columns
    assert transformed["continuous__missing"].eq(1).all()
    assert transformed.isna().sum().sum() == 0


def test_knn_policy_keeps_binary_mode_imputation() -> None:
    fitted = _preprocessor("knn").fit(_training_frame())

    assert fitted.numeric_pipeline_.binary_columns_ == ["binary"]
    assert fitted.numeric_pipeline_.binary_imputer_ is not None
    assert fitted.numeric_pipeline_.continuous_imputer_.__class__.__name__ == "KNNImputer"


def test_safe_feature_names_preserve_values_and_are_unique() -> None:
    frame = pd.DataFrame(
        {
            "numeric": [1.0, 2.0, 3.0, 4.0],
            "phenotype": ["[resistant]", "<resistant>", "[resistant]", "other"],
        }
    )
    kwargs = dict(
        numeric_columns=["numeric"],
        categorical_columns=["phenotype"],
        categorical_handling="one_hot",
        scale="none",
    )
    original = build_preprocessor(**kwargs).fit_transform(frame)
    safe_preprocessor = build_preprocessor(**kwargs, safe_feature_names=True).fit(frame)
    safe = safe_preprocessor.transform(frame)

    np.testing.assert_array_equal(original.to_numpy(), safe.to_numpy())
    assert len(safe.columns) == len(set(safe.columns))
    assert all(set(name) <= set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_") for name in safe.columns)
    assert safe.columns.tolist() == safe_preprocessor.get_feature_names_out().tolist()
    assert safe_preprocessor.feature_name_mapping_["phenotype_[resistant]"] != safe_preprocessor.feature_name_mapping_["phenotype_<resistant>"]
    assert safe_preprocessor.transform(frame).columns.tolist() == safe.columns.tolist()


def test_shared_hash_split_is_outcome_independent_and_reproducible() -> None:
    first = _stable_test_assignment("patient-123", random_state=42, test_size=0.35)
    second = _stable_test_assignment("patient-123", random_state=42, test_size=0.35)
    changed_seed = _stable_test_assignment("patient-123", random_state=7, test_size=0.35)

    assert first == second
    assert isinstance(changed_seed, bool)


def test_one_standard_error_rule_prefers_fewer_features() -> None:
    comparison = pd.DataFrame(
        [
            {
                "target": "sepsis",
                "main_metric": "roc_auc",
                "selection_metric": "average_precision",
                "selection_score": 0.80,
                "selection_standard_error": 0.02,
                "final_n_features": 150,
            },
            {
                "target": "sepsis",
                "main_metric": "roc_auc",
                "selection_metric": "average_precision",
                "selection_score": 0.79,
                "selection_standard_error": 0.01,
                "final_n_features": 20,
            },
        ]
    )

    ranked = _ranking_table(comparison)

    recommendation = ranked.loc[ranked["recommended_by_one_se"]].iloc[0]
    assert recommendation["final_n_features"] == 20


def test_multiclass_ranking_uses_pr_not_yaml_log_loss() -> None:
    comparison = pd.DataFrame(
        [
            {
                "target": "culture",
                "main_metric": "log_loss",
                "selection_metric": "average_precision_ovr_macro",
                "selection_score": 0.70,
                "validation_main_metric": 0.60,
                "selection_standard_error": 0.01,
                "final_n_features": 10,
            },
            {
                "target": "culture",
                "main_metric": "log_loss",
                "selection_metric": "average_precision_ovr_macro",
                "selection_score": 0.60,
                "validation_main_metric": 0.40,
                "selection_standard_error": 0.01,
                "final_n_features": 10,
            },
        ]
    )

    ranked = _ranking_table(comparison)

    assert ranked.loc[ranked["validation_rank"] == 1, "validation_main_metric"].iloc[0] == 0.60
