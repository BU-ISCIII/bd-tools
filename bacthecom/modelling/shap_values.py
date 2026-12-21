"""Compute SHAP values and persist feature-expression data for a fitted pipeline."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .reporting import log_progress, save_json


EXPLAIN_ROWS = 1000
BACKGROUND_ROWS = 100


def _unwrap_estimator(estimator):
    """Return the fitted estimator understood by SHAP.

    The training pipeline uses a small CatBoost wrapper to pass native
    categorical columns to CatBoost.  SHAP's generic explainer does not
    recognise that wrapper, but it can explain the fitted CatBoost object it
    owns.  Other estimators are already SHAP-compatible and are returned as-is.
    """
    return getattr(estimator, "model_", estimator)


def _make_explainer(estimator, background, shap):
    """Build a SHAP explainer for the fitted estimator.

    TreeExplainer can explain the uncalibrated tree estimator directly, but a
    ``CalibratedClassifierCV`` is a meta-estimator whose output is produced by
    the calibration layer.  Explaining only its underlying tree would not
    explain the probabilities used by the trained pipeline.  Use SHAP's
    callable path for calibrated classifiers so the explanation targets the
    calibrated positive-class probability.
    """
    if estimator.__class__.__name__ == "CalibratedClassifierCV":
        def predict_positive(data):
            return estimator.predict_proba(data)[:, 1]

        # Force the model-agnostic path.  Leaving algorithm selection to SHAP
        # can choose an exact/partition explainer for a callable and make a
        # 1000-row explanation unexpectedly exponential in feature count.
        return shap.Explainer(predict_positive, background, algorithm="permutation")
    # SHAP's tree loader is incompatible with some newer XGBoost models whose
    # base_score is stored as a vector.  Use the callable model-agnostic path
    # for XGBClassifier, targeting the positive-class probability explicitly.
    if estimator.__class__.__name__.startswith("XGB"):
        def predict_positive(data):
            return estimator.predict_proba(data)[:, 1]

        return shap.Explainer(predict_positive, background, algorithm="permutation")
    return shap.Explainer(_unwrap_estimator(estimator), background)


def _save_matrix(path, values_by_output, feature_names, row_index, target):
    """Save a human-readable SHAP matrix alongside the compressed arrays."""
    matrix = pd.DataFrame({"row_index": row_index, "target": target})
    single_output = len(values_by_output) == 1
    for output, values in values_by_output.items():
        prefix = "" if single_output else f"{output}__"
        for column, feature in enumerate(feature_names):
            matrix[f"{prefix}{feature}"] = values[:, column]
    matrix.to_csv(path, index=False)


def _save_feature_expression(path, transformed, feature_names, row_index, target):
    """Persist all transformed rows for category-level expression analyses."""
    expression = pd.DataFrame(transformed, columns=feature_names, index=row_index)
    expression.insert(0, "row_index", row_index)
    expression.insert(1, "target", np.asarray(target))
    expression.to_csv(path, index=False)


def save_shap_values(model, X, y, output_dir, run_name, seed, split=None):
    """Save transformed features, row-level SHAP values and mean absolute importance."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    names = []
    X_explain = None
    X_background = None
    rng = np.random.RandomState(seed)
    explain_idx = np.sort(rng.choice(len(X), min(len(X), EXPLAIN_ROWS), replace=False))
    background_idx = np.sort(rng.choice(len(X), min(len(X), BACKGROUND_ROWS), replace=False))
    X_explain_raw = X.iloc[explain_idx]
    X_background_raw = X.iloc[background_idx]
    log_progress(
        f"SHAP {run_name}: transforming {len(X_explain_raw)} rows "
        f"({len(X)} eligible rows total)"
    )

    try:
        fitted_transform = model[:-1]
        X_explain = fitted_transform.transform(X_explain_raw)
        X_background = fitted_transform.transform(X_background_raw)
        names = list(fitted_transform.get_feature_names_out())
        if not isinstance(X_explain, pd.DataFrame):
            X_explain = pd.DataFrame(X_explain, columns=names, index=X_explain_raw.index)
        if not isinstance(X_background, pd.DataFrame):
            X_background = pd.DataFrame(X_background, columns=names, index=X_background_raw.index)

        # SHAP remains sampled for computational cost, but feature-expression
        # analyses need the complete population to reproduce confusion-matrix
        # category counts. Persist the transformed rows without SHAP values.
        X_expression = fitted_transform.transform(X)
        if hasattr(X_expression, "toarray"):
            X_expression = X_expression.toarray()
        _save_feature_expression(
            output_dir / "feature_expression.csv",
            X_expression,
            names,
            X.index,
            y.loc[X.index].to_numpy(),
        )

        log_progress(f"SHAP {run_name}: explaining {X_explain.shape[1]} transformed features")
        import shap

        estimator = model.named_steps["model"]
        explainer = _make_explainer(estimator, X_background, shap)
        explanation = explainer(X_explain)
        values = np.asarray(getattr(explanation, "values", explanation))
        if values.ndim == 2:
            values_by_output = {"output": values}
        elif values.ndim == 3:
            class_labels = getattr(estimator, "classes_", None)
            values_by_output = {
                (f"class_{class_labels[index]}" if class_labels is not None and index < len(class_labels)
                 else f"output_{index}"): values[:, :, index]
                for index in range(values.shape[2])
            }
        else:
            raise ValueError(f"Unsupported SHAP array shape: {values.shape}")

        np.savez_compressed(output_dir / "shap_values.npz", **values_by_output)
        features = X_explain.copy()
        features.insert(0, "row_index", X_explain.index)
        features.insert(1, "target", y.loc[X_explain.index].to_numpy())
        features.to_csv(output_dir / "shap_features.csv", index=False)
        _save_matrix(
            output_dir / "shap_matrix.csv",
            values_by_output,
            names,
            X_explain.index,
            y.loc[X_explain.index].to_numpy(),
        )

        importance = []
        for output, array in values_by_output.items():
            for feature, score in zip(names, np.mean(np.abs(array), axis=0)):
                importance.append({
                    "output": output,
                    "feature": feature,
                    "mean_abs_shap": float(score),
                })
        pd.DataFrame(importance).sort_values(
            ["output", "mean_abs_shap"], ascending=[True, False]
        ).to_csv(output_dir / "shap_importance.csv", index=False)
        save_json(output_dir / "shap_metadata.json", {
            "status": "complete",
            "run": run_name,
            "split": split,
            "explainer": type(explainer).__name__,
            "total_rows": int(len(X)),
            "explained_rows": int(len(X_explain)),
            "background_rows": int(len(X_background)),
            "features": names,
            "outputs": list(values_by_output),
            "files": [
                "shap_values.npz",
                "shap_features.csv",
                "shap_matrix.csv",
                "shap_importance.csv",
                "feature_expression.csv",
            ],
        })
        log_progress(f"SHAP {run_name}: saved row-level values and feature importance")
    except Exception as exc:
        save_json(output_dir / "shap_metadata.json", {
            "status": "failed",
            "run": run_name,
            "split": split,
            "error": f"{type(exc).__name__}: {exc}",
            "total_rows": int(len(X)),
            "explained_rows": 0 if X_explain is None else int(len(X_explain)),
            "background_rows": 0 if X_background is None else int(len(X_background)),
            "features": names,
        })
        log_progress(f"SHAP {run_name}: failed ({type(exc).__name__}: {exc})")
