"""Write fit-specific, row-traceable preprocessing audit tables."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .reporting import save_json


def save_preprocessing_audit(
    pipeline, X_train, output_dir, *, groups=None, row_identifiers=None,
    transform_frames=None, transform_identifiers=None,
):
    """Persist decisions learned by one fitted pipeline, using its fit rows only."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    steps = pipeline.named_steps
    columns_step = steps.get("columns")
    input_columns = list(columns_step.columns) if columns_step is not None else list(X_train.columns)
    raw = X_train.loc[:, input_columns]
    identifiers = X_train if row_identifiers is None else row_identifiers.reindex(X_train.index)
    frames = {"fit_train": raw}
    frames.update({name: frame.loc[:, input_columns] for name, frame in (transform_frames or {}).items()})
    preprocessor = steps["preprocess"]
    constant_filter = steps["constant_features"]
    correlation = steps["correlation_filter"]

    missing = raw.isna().sum()
    missingness = pd.DataFrame({
        "feature": raw.columns,
        "n_rows": len(raw),
        "missing_count": [int(missing[column]) for column in raw.columns],
        "missing_fraction": [float(missing[column] / len(raw)) if len(raw) else np.nan for column in raw.columns],
    })
    threshold = preprocessor.max_feature_missing_fraction
    dropped_missing = set(getattr(preprocessor, "dropped_missing_features_", []))
    missingness["missingness_cutoff"] = threshold
    missingness["dropped_for_missingness"] = missingness["feature"].isin(dropped_missing)
    missingness["status"] = np.where(missingness["dropped_for_missingness"], "dropped", "kept")
    missingness.sort_values(["missing_fraction", "feature"], ascending=[False, True]).to_csv(
        output_dir / "missingness_by_feature.csv", index=False
    )
    missingness_partitions = []
    for partition, frame in frames.items():
        for feature in input_columns:
            missing_count = int(frame[feature].isna().sum())
            missingness_partitions.append({
                "partition": partition,
                "feature": feature,
                "n_rows": int(len(frame)),
                "missing_count": missing_count,
                "missing_fraction": float(missing_count / len(frame)) if len(frame) else np.nan,
                "dropped_by_fit_missingness_rule": feature in dropped_missing,
            })
    pd.DataFrame(missingness_partitions).sort_values(
        ["partition", "missing_fraction", "feature"], ascending=[True, False, True]
    ).to_csv(output_dir / "missingness_by_partition.csv", index=False)

    constant_features = list(getattr(constant_filter, "constant_features_", []))
    constant_names = list(getattr(constant_filter, "feature_names_in_", []))
    constant_unique = getattr(constant_filter, "n_unique_", pd.Series(dtype=float))
    constant_values = getattr(constant_filter, "constant_values_", {})
    constant_rows = pd.DataFrame({
        "feature": constant_names,
        "n_rows": int(getattr(constant_filter, "n_rows_in_", len(raw))),
        "n_unique": [int(constant_unique.get(feature, np.nan)) for feature in constant_names],
        "constant_value": [
            constant_values.get(feature, np.nan) if feature in constant_features else np.nan
            for feature in constant_names
        ],
        "status": ["dropped" if feature in constant_features else "kept" for feature in constant_names],
    })
    constant_rows.to_csv(output_dir / "constant_features.csv", index=False)

    corr = getattr(correlation, "correlation_matrix_", pd.DataFrame())
    corr.to_csv(output_dir / "correlation_matrix.csv")
    pairs = pd.DataFrame(getattr(correlation, "correlation_pairs_", []))
    if pairs.empty:
        pairs = pd.DataFrame(columns=[
            "feature_1", "feature_2", "abs_spearman", "feature_1_variance",
            "feature_2_variance", "higher_variance_feature", "feature_1_status",
            "feature_2_status",
        ])
    pairs.to_csv(output_dir / "correlation_pairs.csv", index=False)
    dropped_corr = set(getattr(correlation, "dropped_features_", []))
    dropped_rows = []
    for feature in sorted(dropped_corr):
        partners = pairs.loc[
            pairs.apply(
                lambda row: (row.get("feature_1") == feature and row.get("feature_2_status") == "kept")
                or (row.get("feature_2") == feature and row.get("feature_1_status") == "kept"),
                axis=1,
            )
        ]
        for _, pair in partners.iterrows():
            dropped_rows.append({
                "dropped_feature": feature,
                "retained_correlated_feature": pair["feature_2"] if pair["feature_1"] == feature else pair["feature_1"],
                "abs_spearman": pair["abs_spearman"],
                "threshold": correlation.threshold,
                "mode": correlation.mode,
                "actually_removed": correlation.mode in {"report_then_drop", "auto_drop"},
            })
    pd.DataFrame(dropped_rows, columns=[
        "dropped_feature", "retained_correlated_feature", "abs_spearman", "threshold", "mode", "actually_removed",
    ]).to_csv(output_dir / "correlated_features_dropped.csv", index=False)

    numeric = preprocessor.numeric_pipeline_
    bounds = getattr(numeric, "iqr_bounds_", {})
    outlier_rows = []
    outlier_summary = []
    for feature, (lower, upper) in bounds.items():
        fit_numeric = raw.loc[:, list(numeric.feature_names_in_)].apply(pd.to_numeric, errors="coerce")
        fit_values = fit_numeric[feature]
        fit_mask = fit_values.lt(lower) | fit_values.gt(upper)
        outlier_summary.append({
            "feature": feature, "lower_bound": float(lower), "upper_bound": float(upper),
            "fit_train_outlier_count": int(fit_mask.sum()), "iqr_multiplier": numeric.iqr_multiplier,
            "action": "replace_with_missing_then_impute",
        })
        output_names = list(numeric.feature_names_out_)
        source_output = feature if feature in output_names else f"{feature}_qcut"
        output_index = output_names.index(source_output) if source_output in output_names else None
        for partition, frame in frames.items():
            numeric_input = frame.loc[:, list(numeric.feature_names_in_)].apply(pd.to_numeric, errors="coerce")
            values = numeric_input[feature]
            mask = values.lt(lower) | values.gt(upper)
            if not mask.any():
                continue
            affected = numeric_input.loc[mask]
            expanded = numeric._append_qcut(numeric._apply_iqr(affected))
            if numeric.imputer_ is None:
                imputed = expanded.to_numpy(dtype=float)
            else:
                imputed = numeric.imputer_.transform(expanded)
            model_values = numeric.scaler_.transform(imputed) if numeric.scaler_ is not None else imputed
            ids = identifiers if partition == "fit_train" else (transform_identifiers or {}).get(partition, frame)
            for position, row_index in enumerate(affected.index):
                row = {
                    "partition": partition,
                    "row_index": row_index,
                    "feature": feature,
                    "original_value": float(values.loc[row_index]),
                    "lower_bound": float(lower), "upper_bound": float(upper),
                    "imputed_value_before_scaling": float(imputed[position, output_index]) if output_index is not None else np.nan,
                    "model_input_value": float(model_values[position, output_index]) if output_index is not None else np.nan,
                    "model_input_feature": source_output if output_index is not None else "not_present_after_qcut",
                    "action": "replace_with_missing_then_impute",
                }
                if "episode_id" in ids:
                    row["episode_id"] = ids.loc[row_index, "episode_id"]
                if "record_id" in ids:
                    row["record_id"] = ids.loc[row_index, "record_id"]
                if partition == "fit_train" and groups is not None:
                    row["patient_group_code"] = groups.loc[row_index]
                outlier_rows.append(row)
    pd.DataFrame(outlier_summary, columns=[
        "feature", "lower_bound", "upper_bound", "fit_train_outlier_count", "iqr_multiplier", "action",
    ]).sort_values("fit_train_outlier_count", ascending=False).to_csv(output_dir / "iqr_outlier_summary.csv", index=False)
    pd.DataFrame(outlier_rows, columns=[
        "partition", "row_index", "episode_id", "record_id", "patient_group_code", "feature", "original_value",
        "lower_bound", "upper_bound", "imputed_value_before_scaling", "model_input_value",
        "model_input_feature", "action",
    ]).to_csv(output_dir / "iqr_outlier_values.csv", index=False)

    imputation_rows = []
    if numeric.imputer_ is not None:
        statistics = getattr(numeric.imputer_, "statistics_", None)
        for index, feature in enumerate(numeric.feature_names_out_):
            value = statistics[index] if statistics is not None and index < len(statistics) else None
            imputation_rows.append({
                "feature": feature, "source": "numeric", "strategy": numeric.impute_numeric,
                "fill_value": value,
                "note": "row-dependent imputation; see iqr_outlier_values.csv" if statistics is None else "",
            })
    if preprocessor.categorical_imputer_ is not None:
        for feature, value in zip(preprocessor.categorical_columns_, preprocessor.categorical_imputer_.statistics_):
            imputation_rows.append({"feature": feature, "source": "categorical", "strategy": preprocessor.impute_categorical, "fill_value": value, "note": ""})
    pd.DataFrame(imputation_rows, columns=["feature", "source", "strategy", "fill_value", "note"]).to_csv(
        output_dir / "imputation_values.csv", index=False
    )
    payload = {
        "schema_version": 1,
        "fit_rows": int(len(raw)),
        "input_features": int(len(input_columns)),
        "missingness_cutoff": threshold,
        "missingness_dropped_features": sorted(dropped_missing),
        "constant_features": sorted(constant_features),
        "correlation": {
            "threshold": correlation.threshold, "mode": correlation.mode,
            "dropped_features": sorted(dropped_corr),
        },
        "iqr": {
            "strategy": numeric.iqr_outlier_handling,
            "multiplier": numeric.iqr_multiplier,
            "outlier_rows": int(len(outlier_rows)),
        },
        "files": [
            "missingness_by_feature.csv", "correlation_matrix.csv", "correlation_pairs.csv",
            "missingness_by_partition.csv",
            "constant_features.csv",
            "correlated_features_dropped.csv", "iqr_outlier_summary.csv", "iqr_outlier_values.csv",
            "imputation_values.csv",
        ],
    }
    save_json(output_dir / "audit.json", payload)
    return payload
