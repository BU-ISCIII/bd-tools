"""Regression checks for the final 03/04/05 predictor preprocessing."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from modelling.feature_filters import apply_iqr_bounds_to_nan, fit_iqr_bounds
from modelling.modelling import _predictor_columns
from modelling.utils import preprocess_train_test_features


def test_zero_width_iqr_preserves_rare_binary_value() -> None:
    train = pd.DataFrame({
        "rare_flag": [0, 0, 0, 0, 0, 1],
        "continuous": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
    })
    test = pd.DataFrame({"rare_flag": [1], "continuous": [100.0]})
    bounds = fit_iqr_bounds(train, iqr_multiplier=5)

    assert "rare_flag" not in bounds
    assert "continuous" in bounds
    assert apply_iqr_bounds_to_nan(train, bounds).loc[5, "rare_flag"] == 1
    cleaned_test = apply_iqr_bounds_to_nan(test, bounds)
    assert cleaned_test.loc[0, "rare_flag"] == 1
    assert np.isnan(cleaned_test.loc[0, "continuous"])


def test_focus_is_encoded_predictor_but_ids_dates_targets_are_not() -> None:
    columns = ["person_id", "fecha_ingreso_urgencias", "foco", "edad", "sepsis"]
    selected = _predictor_columns(
        columns, {"sepsis"}, ["person_id", "fecha_ingreso_urgencias", "foco"]
    )
    assert selected == ["foco", "edad"]

    train = pd.DataFrame({
        "foco": ["pulmonar", "urinario", "pulmonar", "urinario"],
        "edad": [40, 50, 60, 70],
    })
    test = pd.DataFrame({"foco": ["pulmonar", "biliar"], "edad": [55, 65]})
    encoded_train, encoded_test = preprocess_train_test_features(
        train, test, na_perc_limit=0.4, impute_missing=True,
        categorical_for_dummies=["foco"],
    )
    assert "foco_pulmonar" in encoded_train
    assert "foco_urinario" in encoded_train
    assert "foco" not in encoded_train
    assert encoded_test.columns.tolist() == encoded_train.columns.tolist()
    assert encoded_test.loc[0, "foco_pulmonar"] == 1
    assert encoded_test.loc[1, ["foco_pulmonar", "foco_urinario"]].sum() == 0
