"""Metric extraction shared by training and plotting."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)

from .reporting import save_json


def _threshold_column(frame: pd.DataFrame) -> tuple[np.ndarray, str]:
    for column, label in (
        ("prediction_label_youden", "youden"),
        ("prediction_label_optimal_f1", "optimal_f1"),
        ("prediction_label", "configured"),
        ("prediction_label_0_5", "0_5"),
    ):
        if column in frame:
            return frame[column].astype(int).to_numpy(), label
    return (frame["prediction"].astype(float).to_numpy() >= 0.5).astype(int), "0_5_fallback"


def _point_metrics(y: np.ndarray, labels: np.ndarray, threshold=None) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
    return {
        "threshold": None if threshold is None else float(threshold),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": float(accuracy_score(y, labels)),
        "precision": float(precision_score(y, labels, zero_division=0)),
        "recall": float(recall_score(y, labels, zero_division=0)),
        "f1": float(f1_score(y, labels, zero_division=0)),
        "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "ppv": float(tp / (tp + fp)) if tp + fp else 0.0,
        "npv": float(tn / (tn + fn)) if tn + fn else 0.0,
    }


def _calibration_bins(y: np.ndarray, score: np.ndarray) -> list[dict]:
    order = np.argsort(score, kind="mergesort")
    bins = np.array_split(order, min(10, len(order)))
    rows = []
    z = 1.96
    for index, selected in enumerate(bins, start=1):
        n = len(selected)
        observed = float(np.mean(y[selected]))
        predicted = float(np.mean(score[selected]))
        denominator = 1 + z * z / n
        center = (observed + z * z / (2 * n)) / denominator
        half = z * np.sqrt(observed * (1 - observed) / n + z * z / (4 * n * n)) / denominator
        rows.append({
            "bin": index, "n": n,
            "mean_predicted_probability": predicted,
            "observed_mortality": observed,
            "observed_mortality_ci_lower": max(0.0, center - half),
            "observed_mortality_ci_upper": min(1.0, center + half),
        })
    return rows


def classification_metrics(frame: pd.DataFrame) -> dict:
    y = frame["target"].astype(int).to_numpy()
    score = frame["prediction"].astype(float).to_numpy()
    labels, primary_threshold = _threshold_column(frame)
    metrics = _point_metrics(y, labels)
    metrics.update({
        "primary_threshold": primary_threshold,
        "n": int(len(y)),
        "positive_count": int(np.sum(y == 1)),
        "negative_count": int(np.sum(y == 0)),
        "prevalence": float(np.mean(y)),
        "roc_auc": float(roc_auc_score(y, score)) if len(np.unique(y)) == 2 else None,
        "average_precision": float(average_precision_score(y, score)) if len(np.unique(y)) == 2 else None,
        "mean_predicted_probability": float(np.mean(score)),
        "observed_mortality": float(np.mean(y)),
        "brier_score": float(brier_score_loss(y, score)),
        "log_loss": float(log_loss(y, np.clip(score, 1e-7, 1 - 1e-7), labels=[0, 1])),
        "calibration_bins": _calibration_bins(y, score),
    })
    operating_points = {}
    confusion_counts = {}
    for suffix, column in (
        ("0_5", "prediction_label_0_5"),
        ("youden", "prediction_label_youden"),
        ("optimal_f1", "prediction_label_optimal_f1"),
        ("target_recall", "prediction_label_target_recall"),
        ("fixed_threshold", "prediction_label"),
    ):
        if column not in frame:
            continue
        point = _point_metrics(y, frame[column].astype(int).to_numpy())
        for threshold_column in (f"threshold_{suffix}", "threshold_fixed"):
            if threshold_column in frame:
                values = frame[threshold_column].astype(float)
                point.update({
                    "threshold_min": float(values.min()),
                    "threshold_median": float(values.median()),
                    "threshold_max": float(values.max()),
                })
                break
        operating_points[suffix] = point
        confusion_counts[suffix] = {key: point[key] for key in ("tn", "fp", "fn", "tp")}
    metrics["operating_points"] = operating_points
    metrics["confusion_counts"] = confusion_counts
    return metrics


def regression_metrics(frame: pd.DataFrame) -> dict:
    y = frame["target"].astype(float).to_numpy()
    prediction = frame["prediction"].astype(float).to_numpy()
    return {
        "n": int(len(y)),
        "mae": float(mean_absolute_error(y, prediction)),
        "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
        "r2": float(r2_score(y, prediction)),
    }


def prediction_metrics(frame: pd.DataFrame, target_type: str) -> dict:
    if target_type in {"binary", "conditional_binary"}:
        return classification_metrics(frame)
    return regression_metrics(frame)


def save_run_metrics(output_dir: Path, run: dict, cfg: dict) -> dict:
    """Persist all metrics that can be computed from completed predictions."""
    output_dir = Path(output_dir)
    target_type = run["benchmark"]["target"]["task_type"]
    document = {
        "schema_version": 1,
        "run": run["name"],
        "target": run["target"],
        "target_type": target_type,
        "metrics_source": "computed during training from persisted predictions",
    }
    prediction_dir = output_dir / "predictions"
    for name, filename in (
        ("in_sample", "insample_predictions.csv"),
        ("training", "oof_predictions.csv"),
        ("test", "test_predictions.csv"),
    ):
        path = prediction_dir / filename
        if name == "in_sample" and not path.is_file():
            legacy_paths = (
                prediction_dir / "insample_prediction.csv",
                prediction_dir / "training_predictions.csv",
            )
            path = next((candidate for candidate in legacy_paths if candidate.is_file()), path)
        if path.is_file():
            document[name] = {
                "prediction_file": f"predictions/{path.name}",
                "metrics": prediction_metrics(pd.read_csv(path), target_type),
            }
    comparison = prediction_dir / "nested_calibration_predictions.csv"
    if comparison.is_file():
        comparison_frame = pd.read_csv(comparison)
        document["nested_calibration_comparison"] = {
            "prediction_file": "predictions/nested_calibration_predictions.csv",
            "methods": {},
        }
        for method in ("sigmoid", "isotonic"):
            column = f"prediction_{method}"
            if column not in comparison_frame:
                continue
            method_frame = comparison_frame.rename(columns={column: "prediction"})
            document["nested_calibration_comparison"]["methods"][method] = {
                "metrics": prediction_metrics(method_frame, target_type),
            }
    save_json(output_dir / "metrics.json", document)
    return document
