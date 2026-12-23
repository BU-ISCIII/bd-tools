#!/usr/bin/env python3
"""Create evaluation plots for one run or every run in a training folder."""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import sys
import warnings
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "DOC/bd-tools"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    precision_recall_fscore_support,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    precision_recall_curve,
)

from bacthecom.modelling.metrics import prediction_metrics

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 12,
    "axes.titlesize": 15,
    "axes.labelsize": 13,
    "xtick.labelsize": 11,
    "ytick.labelsize": 11,
    "legend.fontsize": 11,
    "axes.linewidth": 0.8,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})

POSTER_DPI = 600


def _save_figure(fig, png_path: Path) -> None:
    """Write a high-resolution publication-ready PNG."""
    fig.savefig(png_path, dpi=POSTER_DPI, bbox_inches="tight")


def _classification_plots(frame: pd.DataFrame, out: Path, scope_label: str) -> dict:
    y = frame["target"].astype(int).to_numpy()
    score = frame["prediction"].astype(float).to_numpy()
    confusion_out = out / "confusion"
    confusion_out.mkdir(parents=True, exist_ok=True)
    if "prediction_label_youden" in frame:
        predicted = frame["prediction_label_youden"].astype(int).to_numpy()
        primary_threshold_name = "Youden-index threshold"
    elif "prediction_label_optimal_f1" in frame:
        predicted = frame["prediction_label_optimal_f1"].astype(int).to_numpy()
        primary_threshold_name = "F1-optimal threshold"
    elif "prediction_label" in frame:
        predicted = frame["prediction_label"].astype(int).to_numpy()
        primary_threshold_name = "Configured threshold"
    else:
        predicted = (score >= 0.5).astype(int)
        primary_threshold_name = "0.50 threshold (fallback)"
    metrics = {
        "accuracy": float(accuracy_score(y, predicted)),
        "precision": float(precision_score(y, predicted, zero_division=0)),
        "recall": float(recall_score(y, predicted, zero_division=0)),
        "f1": float(f1_score(y, predicted, zero_division=0)),
    }
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    metrics.update({
        "sensitivity": float(tp / (tp + fn)) if tp + fn else 0.0,
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "ppv": float(tp / (tp + fp)) if tp + fp else 0.0,
        "npv": float(tn / (tn + fn)) if tn + fn else 0.0,
    })
    if len(np.unique(y)) == 2:
        positive_count = int(np.sum(y == 1))
        negative_count = int(np.sum(y == 0))
        metrics["n"] = int(len(y))
        metrics["positive_count"] = positive_count
        metrics["negative_count"] = negative_count
        metrics["prevalence"] = float(positive_count / len(y)) if len(y) else 0.0
        metrics["roc_auc"] = float(roc_auc_score(y, score))
        metrics["average_precision"] = float(average_precision_score(y, score))
        metrics["mean_predicted_probability"] = float(np.mean(score))
        metrics["observed_mortality"] = float(np.mean(y))
        metrics["brier_score"] = float(brier_score_loss(y, score))

        # Equal-count bins are more stable than fixed-width bins for rare outcomes.
        order = np.argsort(score, kind="mergesort")
        bins = np.array_split(order, min(10, len(order)))
        calibration_rows = []
        z = 1.96
        for bin_index, indices in enumerate(bins, start=1):
            n_bin = len(indices)
            observed = float(np.mean(y[indices]))
            predicted = float(np.mean(score[indices]))
            denominator = 1 + z * z / n_bin
            center = (observed + z * z / (2 * n_bin)) / denominator
            half_width = z * np.sqrt(observed * (1 - observed) / n_bin + z * z / (4 * n_bin * n_bin)) / denominator
            calibration_rows.append({
                "bin": bin_index, "n": n_bin,
                "mean_predicted_probability": predicted,
                "observed_mortality": observed,
                "observed_mortality_ci_lower": max(0.0, center - half_width),
                "observed_mortality_ci_upper": min(1.0, center + half_width),
            })
        calibration = pd.DataFrame(calibration_rows)
        fig, ax = plt.subplots(figsize=(7, 6))
        yerr = np.vstack((
            calibration.observed_mortality - calibration.observed_mortality_ci_lower,
            calibration.observed_mortality_ci_upper - calibration.observed_mortality,
        ))
        ax.errorbar(
            calibration.mean_predicted_probability, calibration.observed_mortality,
            yerr=yerr, fmt="o-", color="#0072B2", ecolor="#6B9DB8",
            linewidth=2.2, markersize=7, capsize=3, label="Observed mortality by risk bin",
        )
        ax.plot([0, 1], [0, 1], "--", color="#555555", linewidth=1.5, label="Perfect calibration")
        ax.axhline(metrics["observed_mortality"], color="#D55E00", linestyle=":", linewidth=1.5,
                   label=f"Overall mortality ({metrics['observed_mortality']:.1%})")
        ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted probability of death",
               ylabel="Observed mortality", title="Calibration curve")
        ax.grid(alpha=0.22, linewidth=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(loc="best", frameon=False)
        ax.text(
            0.03, 0.97,
            f"Mean predicted: {metrics['mean_predicted_probability']:.1%}\n"
            f"Observed: {metrics['observed_mortality']:.1%}\nBrier score: {metrics['brier_score']:.3f}",
            transform=ax.transAxes, va="top", ha="left", fontsize=10,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "edgecolor": "#D5DDE3", "alpha": 0.9},
        )
        fig.tight_layout()
        _save_figure(fig, out / "calibration_curve.png")
        plt.close(fig)

        fpr, tpr, _ = roc_curve(y, score)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(fpr, tpr, label=f"ROC AUC = {metrics['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="0.55", label="Chance")
        ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="lower right")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        _save_figure(fig, out / "roc_curve.png")
        plt.close(fig)

        precision, recall, _ = precision_recall_curve(y, score)
        fig, ax = plt.subplots(figsize=(6, 5))
        ax.plot(recall, precision, label=f"Average precision = {metrics['average_precision']:.3f}")
        ax.set(xlabel="Recall", ylabel="Precision", title="Precision–recall curve", xlim=(0, 1), ylim=(0, 1.02))
        ax.legend(loc="best")
        ax.grid(alpha=0.2)
        fig.tight_layout()
        _save_figure(fig, out / "precision_recall_curve.png")
        plt.close(fig)

    def save_confusion(labels, name, title):
        cm = confusion_matrix(y, labels, labels=[0, 1])
        row_totals = cm.sum(axis=1, keepdims=True)
        row_percent = np.divide(cm, row_totals, out=np.zeros_like(cm, dtype=float), where=row_totals != 0) * 100
        precision, recall, f1, support = precision_recall_fscore_support(
            y, labels, labels=[0, 1], zero_division=0
        )
        macro = {
            "precision": float(np.mean(precision)),
            "recall": float(np.mean(recall)),
            "f1": float(np.mean(f1)),
        }
        accuracy = float(accuracy_score(y, labels))
        fig = plt.figure(figsize=(10.8, 5.8), facecolor="white")
        grid = fig.add_gridspec(1, 2, width_ratios=[1.2, 0.8], wspace=0.34)
        ax = fig.add_subplot(grid[0, 0])
        metric_ax = fig.add_subplot(grid[0, 1])
        image = ax.imshow(row_percent, cmap="Blues", vmin=0, vmax=100, aspect="equal")
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Non-mortality (0)", "Mortality (1)"],
               yticklabels=["Non-mortality (0)", "Mortality (1)"], xlabel="Predicted class",
               ylabel="Observed class", title=title)
        ax.tick_params(length=0, pad=8)
        ax.set_xticks(np.arange(-.5, 2, 1), minor=True)
        ax.set_yticks(np.arange(-.5, 2, 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=2.2)
        ax.tick_params(which="minor", bottom=False, left=False)
        for i in range(2):
            for j in range(2):
                rgba = image.cmap(image.norm(row_percent[i, j]))
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                text_color = "white" if luminance < 0.50 else "#17324d"
                ax.text(j, i, f"{cm[i, j]:,}\n{row_percent[i, j]:.1f}%",
                        ha="center", va="center", color=text_color, fontsize=17,
                        fontweight="bold", linespacing=1.35)
        colorbar = fig.colorbar(image, ax=ax, shrink=0.84, pad=0.04)
        colorbar.set_label("Percentage within observed class", labelpad=10)
        colorbar.set_ticks([0, 25, 50, 75, 100])
        metric_ax.axis("off")
        metric_ax.text(
            0.0, 0.98, "Classification metrics", transform=metric_ax.transAxes,
            ha="left", va="top", fontsize=14, fontweight="bold", color="#17324d",
        )
        metric_lines = [
            ("Accuracy", accuracy),
            ("Macro precision", macro["precision"]),
            ("Macro recall", macro["recall"]),
            ("Macro F1", macro["f1"]),
            ("", None),
            ("Class 0 · Non-mortality", None),
            ("  Precision", float(precision[0])),
            ("  Recall / specificity", float(recall[0])),
            ("  F1", float(f1[0])),
            ("  Support", int(support[0])),
            ("", None),
            ("Class 1 · Mortality", None),
            ("  Precision / PPV", float(precision[1])),
            ("  Recall / sensitivity", float(recall[1])),
            ("  F1", float(f1[1])),
            ("  Support", int(support[1])),
        ]
        y_position = 0.88
        for label, value in metric_lines:
            if value is None:
                if label:
                    metric_ax.text(
                        0.0, y_position, label, transform=metric_ax.transAxes,
                        ha="left", va="top", fontsize=11, fontweight="bold", color="#3976a8",
                    )
                    y_position -= 0.07
                else:
                    y_position -= 0.045
                continue
            formatted = f"{int(value):,}" if label.endswith("Support") else f"{value:.3f}"
            metric_ax.text(
                0.02, y_position, label, transform=metric_ax.transAxes,
                ha="left", va="top", fontsize=10.5, color="#283747",
            )
            metric_ax.text(
                0.98, y_position, formatted, transform=metric_ax.transAxes,
                ha="right", va="top", fontsize=10.5, fontweight="bold", color="#17324d",
            )
            y_position -= 0.055
        _save_figure(fig, confusion_out / name)
        plt.close(fig)

    operating_points = {}
    confusion_counts = {}
    if "prediction_label" in frame:
        fixed_threshold = float(frame["threshold_fixed"].astype(float).median()) if "threshold_fixed" in frame else 0.5
        fixed_predicted = frame["prediction_label"].astype(int).to_numpy()
        tn, fp, fn, tp = confusion_matrix(y, fixed_predicted, labels=[0, 1]).ravel()
        confusion_counts["fixed_threshold"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        operating_points["fixed_threshold"] = {
            "threshold": fixed_threshold,
            "metrics": {
                "accuracy": float(accuracy_score(y, fixed_predicted)),
                "precision": float(precision_score(y, fixed_predicted, zero_division=0)),
                "recall": float(recall_score(y, fixed_predicted, zero_division=0)),
                "f1": float(f1_score(y, fixed_predicted, zero_division=0)),
            },
        }
        save_confusion(fixed_predicted, "confusion_matrix_fixed_threshold.png", f"Confusion matrix · threshold {fixed_threshold:.3g}")
    for suffix, label_column, title in (
        ("0_5", "prediction_label_0_5", "Fixed 0.50 threshold"),
        ("youden", "prediction_label_youden", "Youden-index threshold"),
        ("optimal_f1", "prediction_label_optimal_f1", "F1-selected threshold"),
        ("target_recall", "prediction_label_target_recall", "Requested-recall threshold"),
    ):
        if label_column not in frame:
            continue
        labels = frame[label_column].astype(int).to_numpy()
        tn, fp, fn, tp = confusion_matrix(y, labels, labels=[0, 1]).ravel()
        confusion_counts[suffix] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
        point = {
            "accuracy": float(accuracy_score(y, labels)),
            "precision": float(precision_score(y, labels, zero_division=0)),
            "recall": float(recall_score(y, labels, zero_division=0)),
            "f1": float(f1_score(y, labels, zero_division=0)),
        }
        threshold_column = "threshold_" + suffix
        if threshold_column in frame:
            thresholds = frame[threshold_column].astype(float)
            point["threshold_min"] = float(thresholds.min())
            point["threshold_median"] = float(thresholds.median())
            point["threshold_max"] = float(thresholds.max())
            if thresholds.nunique() == 1:
                point["threshold"] = float(thresholds.iloc[0])
        operating_points[suffix] = point
        save_confusion(labels, f"confusion_matrix_{suffix}.png", title)
    metrics["operating_points"] = operating_points
    if confusion_counts:
        metrics["confusion_counts"] = confusion_counts
    return metrics


def _regression_plots(frame: pd.DataFrame, out: Path, scope_label: str) -> dict[str, float]:
    y = frame["target"].astype(float).to_numpy()
    pred = frame["prediction"].astype(float).to_numpy()
    residual = y - pred
    metrics = {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y, pred))),
        "r2": float(r2_score(y, pred)),
    }
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(y, pred, s=12, alpha=0.45)
    bounds = [float(min(y.min(), pred.min())), float(max(y.max(), pred.max()))]
    ax.plot(bounds, bounds, "--", color="0.4")
    ax.set(xlabel="Observed", ylabel="Predicted", title="Observed vs predicted")
    ax.grid(alpha=0.2)
    fig.tight_layout()
    _save_figure(fig, out / "observed_vs_predicted.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.hist(residual, bins=35, color="#3976a8", alpha=0.85)
    ax.set(xlabel="Observed − predicted", ylabel="Rows", title="Prediction residuals")
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    _save_figure(fig, out / "residuals.png")
    plt.close(fig)
    return metrics


def _plot_metrics(
    metrics: dict,
    out: Path,
    title: str,
    filename: str,
    radar_overlays: list[tuple[str, dict]] | None = None,
) -> None:
    """Render grouped text metrics beside a six-axis performance hexagon."""
    radar_names = ("Sensitivity", "Specificity", "ROC AUC", "Accuracy", "PPV", "NPV")
    radar_keys = ("sensitivity", "specificity", "roc_auc", "accuracy", "ppv", "npv")
    radar_values = [float(metrics.get(key, 0.0) or 0.0) for key in radar_keys]
    angles = np.linspace(0, 2 * np.pi, len(radar_names), endpoint=False).tolist()
    angles += angles[:1]
    values = radar_values + radar_values[:1]

    fig = plt.figure(figsize=(12, 6.4), facecolor="white")
    grid = fig.add_gridspec(1, 2, width_ratios=[1.15, 0.85], wspace=0.25)
    text_ax = fig.add_subplot(grid[0, 0]); text_ax.axis("off")
    text_ax.text(0.02, 0.98, title, fontsize=16, weight="bold", va="top", transform=text_ax.transAxes)

    groups = [
        ("Data", (("N", "n"), ("Positive count", "positive_count"),
                  ("Negative count", "negative_count"), ("Prevalence", "prevalence"))),
        ("Discrimination and calibration", (("ROC AUC", "roc_auc"),
                  ("Average precision", "average_precision"), ("Brier score", "brier_score"),
                  ("Log loss", "log_loss"))),
        ("Operating point", (("Threshold", "primary_threshold"), ("F1", "f1"),
                  ("Recall / sensitivity", "sensitivity"), ("Specificity", "specificity"),
                  ("PPV", "ppv"), ("NPV", "npv"))),
    ]
    y = 0.86
    for group_name, entries in groups:
        text_ax.text(0.02, y, group_name, fontsize=12, weight="bold", color="#2878A5", transform=text_ax.transAxes)
        y -= 0.055
        for label, key in entries:
            value = metrics.get(key)
            if value is None or isinstance(value, (dict, list)):
                continue
            if key in {"n", "positive_count", "negative_count"}:
                rendered = f"{int(value):,}"
            elif key == "primary_threshold" and isinstance(value, str):
                rendered = value
            else:
                rendered = f"{float(value):.4f}"
            text_ax.text(0.04, y, label, fontsize=10.5, color="#283747", transform=text_ax.transAxes)
            text_ax.text(0.96, y, rendered, fontsize=10.5, weight="bold", ha="right", color="#17324d", transform=text_ax.transAxes)
            y -= 0.043
        y -= 0.025

    radar_ax = fig.add_subplot(grid[0, 1], polar=True)
    radar_ax.set_theta_offset(np.pi / 2); radar_ax.set_theta_direction(-1)
    if radar_overlays:
        overlay_colors = plt.cm.Greys(np.linspace(0.45, 0.75, len(radar_overlays)))
        for color, (label, fold_metrics) in zip(overlay_colors, radar_overlays):
            fold_values = [float(fold_metrics.get(key, 0.0) or 0.0) for key in radar_keys]
            radar_ax.plot(
                angles, fold_values + fold_values[:1], color=color, linewidth=1.0,
                alpha=0.85, label=label,
            )
    radar_ax.plot(angles, values, color="#2878A5", linewidth=2.2)
    radar_ax.fill(angles, values, color="#2878A5", alpha=0.20)
    radar_ax.set_xticks(angles[:-1]); radar_ax.set_xticklabels(radar_names, fontsize=10)
    radar_ax.set_ylim(0, 1); radar_ax.set_yticks([0.25, 0.5, 0.75, 1.0]); radar_ax.set_yticklabels([".25", ".50", ".75", "1.00"], fontsize=8)
    radar_ax.set_title("Performance profile", pad=22, fontsize=13)
    if radar_overlays:
        radar_ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.28), frameon=False, fontsize=8, ncol=2)
    radar_ax.grid(alpha=0.35)
    # ``tight_layout`` does not support polar axes reliably and emits a
    # warning here (the radar chart is a polar axis).  The two-panel layout is
    # fixed, so use explicit margins instead; leave extra room for the
    # optional legend below the radar chart.
    fig.subplots_adjust(left=0.03, right=0.98, top=0.94, bottom=0.18, wspace=0.25)
    _save_figure(fig, out / filename)
    plt.close(fig)


def _plot_prediction_density(frame: pd.DataFrame, run_dir: Path, out: Path, scope_label: str) -> None:
    """Plot binary prediction scores by observed class and mark the decision threshold."""
    y = frame["target"].astype(int).to_numpy()
    scores = frame["prediction"].astype(float).to_numpy()
    config_path = run_dir / "run_config.json"
    thresholds = []
    for column, label, color in (
        ("threshold_youden", "Youden-index threshold", "#d95f02"),
        ("threshold_optimal_f1", "F1-optimal threshold", "#17324d"),
        ("threshold_target_recall", "Recall-target threshold", "#7b3294"),
    ):
        if column in frame and frame[column].notna().any():
            thresholds.append((float(frame[column].astype(float).median()), label, color))
    if config_path.is_file():
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
            configured = config.get("configuration", {}).get("training", {}).get("threshold")
            if configured is not None and not thresholds:
                thresholds.append((float(configured), "Configured threshold", "#17324d"))
        except (OSError, ValueError, TypeError):
            pass

    grid = np.linspace(0.0, 1.0, 500)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    for label, color in ((0, "#3976a8"), (1, "#c34b40")):
        class_scores = scores[y == label]
        if not len(class_scores):
            continue
        if len(class_scores) > 1 and np.std(class_scores) > 1e-10:
            density = gaussian_kde(class_scores)(grid)
        else:
            # Keep constant-score models plottable with a narrow Gaussian kernel.
            bandwidth = 0.02
            density = np.exp(-0.5 * ((grid - class_scores[0]) / bandwidth) ** 2)
            density /= bandwidth * np.sqrt(2 * np.pi)
        ax.plot(grid, density, color=color, label=f"Observed class {label}")
        ax.fill_between(grid, density, color=color, alpha=0.18)
    if not thresholds:
        thresholds.append((0.5, "0.50 fallback", "#17324d"))
    for threshold, label, color in thresholds:
        ax.axvline(threshold, color=color, linestyle="--", linewidth=1.6,
                   label=f"{label} = {threshold:g}")
    ax.set(xlim=(0, 1), xlabel="Predicted probability", ylabel="Density",
           title="Prediction score density by observed class")
    ax.grid(alpha=0.2)
    ax.legend(loc="best")
    fig.tight_layout()
    _save_figure(fig, out / "prediction_kde.png")
    plt.close(fig)


def _plot_shap(predictions_dir: Path, out: Path, scope: str = "development") -> None:
    # Split-specific SHAP artifacts live under one shared directory. Keep the
    # historical fallback so older runs remain plottable.
    artifact_dir = predictions_dir / "shap" / f"shap_{scope}"
    if not artifact_dir.is_dir() and scope == "development":
        artifact_dir = predictions_dir
    elif not artifact_dir.is_dir() and scope == "test":
        artifact_dir = predictions_dir / "shap_test"
    if not (artifact_dir / "shap_importance.csv").is_file() and (predictions_dir.parent / "shap_importance.csv").is_file():
        artifact_dir = predictions_dir.parent
    importance_path = artifact_dir / "shap_importance.csv"
    if importance_path.is_file():
        importance = pd.read_csv(importance_path)
        if {"feature", "mean_abs_shap"} <= set(importance.columns):
            ranked = importance.groupby("feature")["mean_abs_shap"].mean().sort_values().tail(25)
            if not ranked.empty:
                fig, ax = plt.subplots(figsize=(9, max(5, 0.34 * len(ranked))))
                ax.barh(ranked.index, ranked.values, color="#2878A5", edgecolor="white", linewidth=0.5)
                ax.set(xlabel="Mean |SHAP value|", title="Global feature importance")
                ax.grid(axis="x", alpha=0.22, linewidth=0.7)
                ax.spines[["top", "right", "left"]].set_visible(False)
                fig.tight_layout()
                _save_figure(fig, out / "shap_summary.png")
                plt.close(fig)

    values_path = artifact_dir / "shap_values.npz"
    features_path = artifact_dir / "shap_features.csv"
    if not values_path.is_file() or not features_path.is_file():
        return
    try:
        with np.load(values_path) as archive:
            key = "class_1" if "class_1" in archive.files else archive.files[0]
            values = np.asarray(archive[key])
        features = pd.read_csv(features_path)
        feature_names = [name for name in features.columns if name not in {"row_index", "target"}]
        count = min(values.shape[0], len(features))
        width = min(values.shape[1], len(feature_names))
        if count == 0 or width == 0:
            return
        values, features = values[:count, :width], features[feature_names[:width]].iloc[:count]
        ranking = np.argsort(np.nanmean(np.abs(values), axis=0))[-min(20, width):]
        fig, ax = plt.subplots(figsize=(10, max(5.5, 0.38 * len(ranking))))
        rng = np.random.default_rng(42)
        for row, col in enumerate(ranking):
            shap = values[:, col]
            feature_values = pd.to_numeric(features.iloc[:, col], errors="coerce").to_numpy(dtype=float)
            valid = np.isfinite(shap) & np.isfinite(feature_values)
            if not valid.any():
                continue
            low, high = np.nanpercentile(feature_values[valid], [1, 99])
            color = np.full(count, 0.5) if high <= low else np.clip((feature_values - low) / (high - low), 0, 1)
            ax.scatter(shap[valid], row + rng.uniform(-0.22, 0.22, int(valid.sum())),
                       c=color[valid], cmap="coolwarm", vmin=0, vmax=1,
                       s=15, alpha=0.78, edgecolors="none", rasterized=True)
        ax.axvline(0, color="#283747", linewidth=1.1, zorder=0)
        labels = [feature_names[i].replace("_", " ") for i in ranking]
        ax.set(yticks=range(len(ranking)), yticklabels=labels, xlabel="SHAP value",
               title="SHAP summary (top 20 features)")
        ax.grid(axis="x", alpha=0.2, linewidth=0.7)
        ax.spines[["top", "right", "left"]].set_visible(False)
        colorbar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap="coolwarm"), ax=ax, pad=0.02)
        colorbar.set_ticks([0, 1])
        colorbar.set_ticklabels(["Low", "High"])
        colorbar.set_label("Feature value")
        fig.tight_layout()
        _save_figure(fig, out / "shap_beeswarm.png")
        plt.close(fig)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"Skipping SHAP beeswarm for {predictions_dir.parent.name}: {exc}")


def _plot_youden_category_shap(predictions_dir: Path, out: Path, top_n: int = 12) -> None:
    """Plot category-specific SHAP enrichment for the Youden confusion groups.

    The persisted SHAP artifacts are generated for the development OOF rows,
    so they are joined to ``oof_predictions.csv`` by row_index.  This keeps
    the category labels and SHAP rows aligned even if either file is sorted
    differently.
    """
    predictions_path = predictions_dir / "oof_predictions.csv"
    values_path = predictions_dir / "shap_values.npz"
    features_path = predictions_dir / "shap_features.csv"
    if not all(path.is_file() for path in (predictions_path, values_path, features_path)):
        return
    try:
        predictions = pd.read_csv(predictions_path)
        features = pd.read_csv(features_path)
        if not {"row_index", "target", "prediction_label_youden"} <= set(predictions.columns):
            print(f"Skipping Youden category SHAP for {predictions_dir.parent.name}: missing prediction columns")
            return
        if "row_index" not in features.columns:
            print(f"Skipping Youden category SHAP for {predictions_dir.parent.name}: missing feature row_index")
            return
        with np.load(values_path) as archive:
            key = "class_1" if "class_1" in archive.files else archive.files[0]
            values = np.asarray(archive[key])
        feature_names = [name for name in features.columns if name not in {"row_index", "target"}]
        count = min(values.shape[0], len(features))
        width = min(values.shape[1], len(feature_names))
        if count == 0 or width == 0:
            return
        values = values[:count, :width]
        features = features.iloc[:count].copy()
        feature_names = feature_names[:width]

        labels = predictions.set_index("row_index")[
            ["target", "prediction_label_youden"]
        ]
        labels = features[["row_index"]].join(labels, on="row_index", how="inner")
        valid = labels["target"].isin([0, 1]) & labels["prediction_label_youden"].isin([0, 1])
        if not valid.any():
            return
        labels = labels.loc[valid].reset_index(drop=True)
        row_positions = np.flatnonzero(valid.to_numpy())
        values = values[row_positions]
        category_codes = {
            (0, 0): ("TN", "#3976A8"),
            (0, 1): ("FP", "#D95F02"),
            (1, 0): ("FN", "#C43D3D"),
            (1, 1): ("TP", "#2A9D68"),
        }
        labels["category"] = [
            category_codes[(int(target), int(predicted))][0]
            for target, predicted in zip(labels["target"], labels["prediction_label_youden"])
        ]

        rows = []
        for category, _color in category_codes.values():
            category_mask = labels["category"].eq(category).to_numpy()
            if not category_mask.any():
                continue
            category_values = values[category_mask]
            abs_mean = np.nanmean(np.abs(category_values), axis=0)
            signed_mean = np.nanmean(category_values, axis=0)
            ranking = np.argsort(np.nan_to_num(abs_mean, nan=-np.inf))[-min(top_n, width):][::-1]
            for index in ranking:
                rows.append({
                    "category": category,
                    "feature": feature_names[index],
                    "mean_abs_shap": float(abs_mean[index]),
                    "mean_shap": float(signed_mean[index]),
                    "n": int(category_mask.sum()),
                })
        if not rows:
            return
        enrichment = pd.DataFrame(rows)
        enrichment.to_csv(out / "youden_confusion_category_shap.csv", index=False)

        fig, axes = plt.subplots(2, 2, figsize=(15, 11), squeeze=False)
        for axis, (category, color) in zip(axes.ravel(), category_codes.values()):
            subset = enrichment.loc[enrichment["category"].eq(category)].sort_values("mean_abs_shap")
            if subset.empty:
                axis.text(0.5, 0.5, "No observations", ha="center", va="center")
                axis.set_axis_off()
                continue
            axis.barh(subset["feature"].str.replace("_", " "), subset["mean_abs_shap"],
                      color=color, edgecolor="white", linewidth=0.5)
            n = int(subset["n"].iloc[0])
            axis.set_title(f"{category} (n={n})", loc="left", fontweight="bold")
            axis.set_xlabel("Mean |SHAP value|")
            axis.grid(axis="x", alpha=0.22, linewidth=0.7)
            axis.spines[["top", "right", "left"]].set_visible(False)
        fig.suptitle("Youden confusion categories · feature enrichment", y=0.995, fontweight="bold")
        fig.tight_layout()
        _save_figure(fig, out / "youden_confusion_category_shap.png")
        plt.close(fig)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"Skipping Youden category SHAP for {predictions_dir.parent.name}: {exc}")


def _plot_youden_category_expression(
    predictions_dir: Path,
    out: Path,
    top_n: int = 12,
    prediction_name: str = "oof_predictions.csv",
    feature_dir: Path | None = None,
) -> None:
    """Plot signed feature-expression differences for Youden categories.

    Unlike SHAP magnitude plots, this shows whether a feature is higher or
    lower in each category than in all remaining categories. Values are
    standardized by the overall feature SD so binary and continuous features
    can be shown together.
    """
    predictions_path = predictions_dir / prediction_name
    feature_dir = feature_dir or predictions_dir
    full_expression_path = feature_dir / "feature_expression.csv"
    features_path = full_expression_path if full_expression_path.is_file() else feature_dir / "shap_features.csv"
    if not predictions_path.is_file() or not features_path.is_file():
        return
    try:
        predictions = pd.read_csv(predictions_path)
        features = pd.read_csv(features_path)
        required = {"row_index", "target", "prediction_label_youden"}
        if not required <= set(predictions.columns) or "row_index" not in features.columns:
            return
        if not full_expression_path.is_file() and len(features) != len(predictions):
            print(
                f"Skipping Youden category expression for {predictions_dir.parent.name}: "
                f"feature matrix has {len(features)} rows but predictions have {len(predictions)}; "
                "regenerate full feature_expression.csv"
            )
            return
        labels = predictions.set_index("row_index")[
            ["target", "prediction_label_youden"]
        ]
        feature_names = [name for name in features.columns if name not in {"row_index", "target"}]
        joined = features[["row_index"] + feature_names].join(labels, on="row_index", how="inner")
        valid = joined["target"].isin([0, 1]) & joined["prediction_label_youden"].isin([0, 1])
        if not valid.any():
            return
        values = joined.loc[valid, feature_names].reset_index(drop=True).apply(pd.to_numeric, errors="coerce")
        joined = joined.loc[valid].reset_index(drop=True)
        category_codes = {
            (0, 0): ("TN", "#3976A8"),
            (0, 1): ("FP", "#D95F02"),
            (1, 0): ("FN", "#C43D3D"),
            (1, 1): ("TP", "#2A9D68"),
        }
        joined["category"] = [
            category_codes[(int(target), int(predicted))][0]
            for target, predicted in zip(joined["target"], joined["prediction_label_youden"])
        ]

        rows = []
        for category, _color in category_codes.values():
            category_mask = joined["category"].eq(category).to_numpy()
            other_mask = ~category_mask
            if not category_mask.any() or not other_mask.any():
                continue
            category_mean = values.loc[category_mask].mean()
            other_mean = values.loc[other_mask].mean()
            overall_sd = values.std(ddof=1).replace(0, np.nan)
            difference = category_mean - other_mean
            standardized = difference / overall_sd
            ranking = standardized.abs().dropna().sort_values().tail(min(top_n, len(feature_names)))
            for feature in ranking.index:
                rows.append({
                    "category": category,
                    "feature": feature,
                    "category_mean": float(category_mean[feature]),
                    "other_categories_mean": float(other_mean[feature]),
                    "difference": float(difference[feature]),
                    "standardized_difference": float(standardized[feature]),
                    "n_category": int(category_mask.sum()),
                    "n_other_categories": int(other_mask.sum()),
                })
        if not rows:
            return
        expression = pd.DataFrame(rows)
        expression.to_csv(out / "youden_confusion_category_expression.csv", index=False)

        fig, axes = plt.subplots(2, 2, figsize=(15, 11), squeeze=False)
        for axis, (category, color) in zip(axes.ravel(), category_codes.values()):
            subset = expression.loc[expression["category"].eq(category)].sort_values("standardized_difference")
            if subset.empty:
                axis.text(0.5, 0.5, "No observations", ha="center", va="center")
                axis.set_axis_off()
                continue
            axis.barh(subset["feature"].str.replace("_", " "), subset["standardized_difference"],
                      color=[color if value >= 0 else "#9AA4AE" for value in subset["standardized_difference"]],
                      edgecolor="white", linewidth=0.5)
            n = int(subset["n_category"].iloc[0])
            axis.axvline(0, color="#283747", linewidth=1.0)
            axis.set_title(f"{category} (n={n})", loc="left", fontweight="bold")
            axis.set_xlabel("Standardized expression difference vs all other categories")
            axis.grid(axis="x", alpha=0.22, linewidth=0.7)
            axis.spines[["top", "right", "left"]].set_visible(False)
        fig.suptitle("Youden confusion categories · directional feature expression", y=0.995, fontweight="bold")
        fig.tight_layout()
        _save_figure(fig, out / "youden_confusion_category_expression.png")
        plt.close(fig)
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"Skipping Youden category expression for {predictions_dir.parent.name}: {exc}")


def _plot_youden_hospital_proportions(run_dir: Path, predictions_dir: Path, out: Path) -> None:
    """Plot Youden TN/FP/FN/TP proportions by hospital for pooled runs."""
    config_path = run_dir / "run_config.json"
    predictions_path = predictions_dir / "oof_predictions.csv"
    if not predictions_path.is_file() or not config_path.is_file():
        return
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))["configuration"]
        run_config = next((item for item in config.get("runs", []) if item.get("name") == run_dir.name), {})
        benchmark_data = run_config.get("benchmark", {}).get("data", {})
        benchmark_hospital = run_config.get("benchmark", {}).get("hospital")
        pooled = (
            isinstance(benchmark_hospital, list)
            or str(benchmark_hospital).casefold() == "all"
            or isinstance(benchmark_data.get("hospital_filter"), list)
        )
        if not pooled:
            return
        predictions = pd.read_csv(predictions_path)
        required = {"row_index", "target", "prediction_label_youden"}
        if not required <= set(predictions.columns):
            return
        data_path = Path(config["data"])
        hospital_col = benchmark_data.get("hospital_column") or benchmark_data.get("centro_column") or "hospital"
        hospitals = pd.read_csv(data_path, usecols=[hospital_col], low_memory=False)[hospital_col]
        predictions["row_index"] = pd.to_numeric(predictions["row_index"], errors="coerce")
        predictions["hospital"] = predictions["row_index"].map(hospitals)
        predictions["hospital"] = predictions["hospital"].astype("string").fillna("<missing>")
        if predictions["hospital"].eq("<missing>").all():
            print(f"Skipping hospital proportions for {run_dir.name}: no hospital labels matched row_index")
            return
        predictions["category"] = [
            {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}.get(
                (int(target), int(predicted)), "unknown"
            )
            for target, predicted in zip(predictions["target"], predictions["prediction_label_youden"])
        ]
        predictions = predictions.loc[predictions["category"].ne("unknown")].copy()
        categories = ["TN", "FP", "FN", "TP"]
        counts = predictions.groupby(["hospital", "category"]).size().unstack(fill_value=0)
        counts = counts.reindex(columns=categories, fill_value=0).sort_index()
        totals = counts.sum(axis=1)
        proportions = counts.div(totals, axis=0)
        report = pd.DataFrame({"hospital": counts.index, "n": totals.values})
        for category in categories:
            report[f"{category}_n"] = counts[category].to_numpy()
            report[f"{category}_proportion"] = proportions[category].to_numpy()
        report["correct_n"] = report["TN_n"] + report["TP_n"]
        report["error_n"] = report["FP_n"] + report["FN_n"]
        report["correct_proportion"] = report["correct_n"] / report["n"]
        report["error_proportion"] = report["error_n"] / report["n"]
        report.to_csv(out / "youden_confusion_category_hospital.csv", index=False)

        colors = {"TN": "#3976A8", "FP": "#D95F02", "FN": "#C43D3D", "TP": "#2A9D68"}
        y = np.arange(len(report))
        fig, axes = plt.subplots(1, 2, figsize=(16, max(5.5, 0.45 * len(report))), sharey=True)
        left = np.zeros(len(report))
        for category in categories:
            values = report[f"{category}_proportion"].to_numpy()
            axes[0].barh(y, values, left=left, color=colors[category], label=category,
                         edgecolor="white", linewidth=0.5)
            left += values
        axes[0].set_title("Confusion categories", loc="left", fontweight="bold")
        axes[0].set_xlabel("Proportion within hospital")
        axes[0].legend(frameon=False, ncol=2)
        axes[0].set_xlim(0, 1)

        axes[1].barh(y, report["correct_proportion"], color="#3976A8", label="Correct (TN + TP)")
        axes[1].barh(y, report["error_proportion"], left=report["correct_proportion"],
                     color="#D95F02", label="Error (FP + FN)")
        axes[1].set_title("Correct vs error", loc="left", fontweight="bold")
        axes[1].set_xlabel("Proportion within hospital")
        axes[1].legend(frameon=False)
        axes[1].set_xlim(0, 1)
        axes[0].set_yticks(y)
        axes[0].set_yticklabels(report["hospital"])
        for axis in axes:
            axis.grid(axis="x", alpha=0.22, linewidth=0.7)
            axis.spines[["top", "right", "left"]].set_visible(False)
        threshold = predictions["threshold_youden"].median() if "threshold_youden" in predictions else np.nan
        title = "Youden confusion proportions by hospital"
        if np.isfinite(threshold):
            title += f" · threshold={threshold:.4g}"
        fig.suptitle(title, y=0.995, fontweight="bold")
        fig.tight_layout()
        _save_figure(fig, out / "youden_confusion_category_hospital.png")
        plt.close(fig)
        for stale_name in ("youden_confusion_category_shap.png", "youden_confusion_category_shap.csv"):
            stale = out / stale_name
            if stale.is_file():
                stale.unlink()
    except (OSError, ValueError, KeyError, IndexError) as exc:
        print(f"Skipping hospital proportions for {run_dir.name}: {exc}")


def _plot_search_histories(predictions_dir: Path, out: Path) -> None:
    history_path = predictions_dir / "rfecv_history.json"
    if history_path.is_file():
        payload = json.loads(history_path.read_text(encoding="utf-8"))
        report = payload.get("full_data", payload)
        history = report.get("history", [])
        if history:
            fig, ax = plt.subplots(figsize=(7, 4.5))
            ax.plot([row["n_features"] for row in history], [row["mean_score"] for row in history], marker="o")
            ax.set(xlabel="Selected features", ylabel=report.get("metric", "CV score"), title="Grouped RFECV")
            ax.invert_xaxis(); ax.grid(alpha=.25); fig.tight_layout()
            _save_figure(fig, out / "rfecv_history.png"); plt.close(fig)
    db_path = predictions_dir / "optuna.db"
    if db_path.is_file():
        try:
            import optuna
            studies = optuna.study.get_all_study_summaries("sqlite:///" + str(db_path))
            if studies:
                study = optuna.load_study(study_name=studies[0].study_name, storage="sqlite:///" + str(db_path))
                trials = [trial for trial in study.trials if trial.value is not None]
                fig, ax = plt.subplots(figsize=(7, 4.5))
                if trials:
                    values = [trial.value for trial in trials]
                    ax.scatter([trial.number + 1 for trial in trials], values, alpha=.7, label="Trial score")
                    ax.step([trial.number + 1 for trial in trials], np.maximum.accumulate(values), where="post", label="Best so far")
                    ax.legend()
                ax.set(xlabel="Optuna trial", ylabel="Grouped CV score", title="Hyperparameter search")
                ax.grid(alpha=.25); fig.tight_layout(); _save_figure(fig, out / "optuna_history.png"); plt.close(fig)
        except (ImportError, ValueError, OSError) as exc:
            print(f"Skipping Optuna history for {predictions_dir.parent.name}: {exc}")

    trials_path = predictions_dir / "trials.csv"
    if trials_path.is_file():
        try:
            trials = pd.read_csv(trials_path)
            trials = trials[trials["value"].notna()].copy()
            if not trials.empty:
                fold_column = "user_attrs_fold_scores"
                fig, ax = plt.subplots(figsize=(8, 4.8))
                ax.plot(trials["number"] + 1, trials["value"], "o-", color="#2878A5", alpha=0.8, label="Mean inner-CV score")
                if fold_column in trials:
                    fold_values = []
                    for raw in trials[fold_column]:
                        try:
                            values = json.loads(raw) if isinstance(raw, str) and raw.startswith("[") else ast.literal_eval(str(raw))
                            fold_values.append(values if isinstance(values, list) else [])
                        except (ValueError, SyntaxError, TypeError):
                            fold_values.append([])
                    for fold_index in range(max((len(values) for values in fold_values), default=0)):
                        values = [row[fold_index] if len(row) > fold_index else np.nan for row in fold_values]
                        ax.plot(trials["number"] + 1, values, "--", linewidth=1.0, alpha=0.55, label=f"Inner fold {fold_index + 1}")
                ax.plot(trials["number"] + 1, trials["value"].cummax(), color="#D55E00", linewidth=2.0, label="Best so far")
                ax.set(xlabel="Optuna trial", ylabel="Validation score", title="Inner validation by trial")
                ax.grid(alpha=.25); ax.legend(frameon=False, ncol=2)
                fig.tight_layout(); _save_figure(fig, out / "optuna_validation_scores.png"); plt.close(fig)
        except (OSError, ValueError, TypeError, SyntaxError) as exc:
            print(f"Skipping trial validation plot for {predictions_dir.parent.name}: {exc}")


def _plot_validation_vs_outer(
    predictions_dir: Path,
    out: Path,
    target_type: str,
    outer_frame: pd.DataFrame,
) -> None:
    """Compare inner selected-CV scores with held-out outer-fold scores."""
    nested = predictions_dir / "nested_cv"
    rows = []
    for fold_dir in sorted(nested.glob("outer_fold_*")) if nested.is_dir() else []:
        summary_path = fold_dir / "optimization_summary.json"
        if not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        try:
            fold_number = int(fold_dir.name.rsplit("_", 1)[-1])
        except ValueError:
            continue
        frame = outer_frame[outer_frame["fold"].astype(int).eq(fold_number)]
        if frame.empty:
            continue
        if target_type in {"binary", "conditional_binary"}:
            outer_score = float(average_precision_score(frame["target"], frame["prediction"]))
            score_name = "Average precision"
        else:
            outer_score = float(-mean_absolute_error(frame["target"], frame["prediction"]))
            score_name = "Negative MAE"
        rows.append({"fold": fold_dir.name, "inner_validation": summary.get("best_cv_score"), "outer_held_out": outer_score})
    if not rows:
        return
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = np.arange(len(table))
    ax.plot(x, table["inner_validation"], "o-", linewidth=2, label="Best inner validation")
    ax.plot(x, table["outer_held_out"], "o-", linewidth=2, label="Outer held-out")
    ax.set(xticks=x, xticklabels=table["fold"], ylabel=score_name, title="Validation versus outer held-out")
    ax.grid(axis="y", alpha=.25); ax.legend(frameon=False)
    fig.tight_layout(); _save_figure(fig, out / "validation_vs_outer.png"); plt.close(fig)


def _plot_error_cases(frame: pd.DataFrame, out: Path) -> None:
    if not {"target", "prediction"} <= set(frame.columns) or frame["target"].nunique() != 2:
        return
    if "prediction_label_optimal_f1" in frame:
        labels = frame["prediction_label_optimal_f1"].astype(int)
    elif "prediction_label" in frame:
        labels = frame["prediction_label"].astype(int)
    elif "prediction_label_target_recall" in frame:
        labels = frame["prediction_label_target_recall"].astype(int)
    else:
        labels = (frame["prediction"] >= .5).astype(int)
    cases = frame.assign(error_type=np.select(
        [(frame["target"].astype(int) == 0) & (labels == 1), (frame["target"].astype(int) == 1) & (labels == 0)],
        ["False positive", "False negative"], default="Correct",
    ))
    counts = cases["error_type"].value_counts().reindex(["False positive", "False negative"], fill_value=0)
    fig, ax = plt.subplots(figsize=(6, 4)); counts.plot.bar(ax=ax, color=["#c34b40", "#3976a8"])
    ax.set(ylabel="Rows", title="False positive and false negative counts"); ax.grid(axis="y", alpha=.2)
    fig.tight_layout(); _save_figure(fig, out / "false_positive_false_negative.png"); plt.close(fig)


def _plot_nested_folds(predictions_dir: Path, out: Path, target_type: str) -> None:
    """Plot metrics from each outer validation fold and available inner OOF folds."""
    nested = predictions_dir / "nested_cv"
    fold_dirs = sorted(nested.glob("outer_fold_*")) if nested.is_dir() else []
    rows = []
    for fold_dir in fold_dirs:
        path = fold_dir / "oof_predictions.csv"
        if not path.is_file():
            continue
        frame = pd.read_csv(path)
        if not {"target", "prediction"} <= set(frame.columns):
            continue
        y, pred = frame.target, frame.prediction.astype(float)
        row = {"fold": fold_dir.name, "n": len(frame)}
        if target_type == "binary":
            labels = frame.get("prediction_label_optimal_f1", frame.get("prediction_label", (pred >= .5).astype(int))).astype(int)
            row.update(average_precision=average_precision_score(y, pred) if y.nunique() == 2 else np.nan,
                       accuracy=accuracy_score(y, labels), f1=f1_score(y, labels, zero_division=0),
                       recall=recall_score(y, labels, zero_division=0))
        else:
            row.update(mae=mean_absolute_error(y, pred), rmse=np.sqrt(mean_squared_error(y, pred)),
                       r2=r2_score(y, pred))
        rows.append(row)
    if not rows:
        return
    table = pd.DataFrame(rows)
    metric_cols = [c for c in table.columns if c not in {"fold", "n"}]
    fig, ax = plt.subplots(figsize=(max(7, len(metric_cols) * 2.2), 4.8))
    table.set_index("fold")[metric_cols].plot.bar(ax=ax)
    ax.set(ylabel="Score", title="Nested outer-fold metrics")
    ax.tick_params(axis="x", rotation=0); ax.grid(axis="y", alpha=.2)
    fig.tight_layout(); _save_figure(fig, out / "nested_fold_metrics.png"); plt.close(fig)


def _plot_best_model_overlays(root: Path) -> None:
    """Write cohort overlays inside each model's target-specific plot folder."""
    grouped: dict[str, list[tuple[str, pd.DataFrame, Path]]] = {}
    for model_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        metadata_path = model_dir / "evaluation_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
        summary_path = model_dir / "summary.json"
        summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else {}
        if metadata.get("target_type", summary.get("target_type")) not in (None, "binary"):
            continue
        predictions = model_dir / "predictions"
        prediction_path = next((p for p in (
            predictions / "nested_oof_predictions.csv", predictions / "oof_predictions.csv"
        ) if p.is_file()), None)
        if prediction_path is None:
            continue
        frame = pd.read_csv(prediction_path)
        if not {"target", "prediction"} <= set(frame.columns) or frame.target.nunique() != 2:
            continue
        inferred_cohort, separator, inferred_target = model_dir.name.partition("__")
        target = str(metadata.get("target") or (inferred_target if separator else model_dir.name))
        cohort = str(metadata.get("cohort") or (inferred_cohort if separator else model_dir.name))
        grouped.setdefault(target, []).append((cohort, frame, model_dir))

    if not grouped:
        return
    palette = ["#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9"]
    for target, models in sorted(grouped.items()):
        fig_roc, ax_roc = plt.subplots(figsize=(8.5, 7.2))
        fig_pr, ax_pr = plt.subplots(figsize=(8.5, 7.2))
        fig_combined, ax_combined = plt.subplots(figsize=(11.5, 7.2))
        for index, (cohort, frame, _) in enumerate(sorted(models, key=lambda item: item[0])):
            color = palette[index % len(palette)]
            y = frame.target.astype(int).to_numpy()
            score = frame.prediction.astype(float).to_numpy()
            prevalence = float(y.mean())
            auc = float(roc_auc_score(y, score))
            ap = float(average_precision_score(y, score))
            fpr, tpr, _ = roc_curve(y, score)
            precision, recall, _ = precision_recall_curve(y, score)
            label = f"{cohort.upper()}  (AUC {auc:.3f}; n={len(y):,})"
            ax_roc.plot(fpr, tpr, color=color, linewidth=2.8, label=label)
            ax_pr.plot(recall, precision, color=color, linewidth=2.8,
                       label=f"{cohort.upper()}  (AP {ap:.3f}; prev. {prevalence:.1%})")
            ax_pr.axhline(prevalence, color=color, linestyle=":", linewidth=1.0, alpha=0.55)
            ax_combined.plot(fpr, tpr, color=color, linewidth=2.5, linestyle="-",
                             label=f"{cohort.upper()} ROC (AUC {auc:.3f})")
            ax_combined.plot(recall, precision, color=color, linewidth=2.5, linestyle="--",
                             label=f"{cohort.upper()} PR (AP {ap:.3f})")
        ax_roc.plot([0, 1], [0, 1], linestyle="--", linewidth=1.5, color="#777777", label="Chance")
        for ax, xlabel, ylabel in ((ax_roc, "False-positive rate", "True-positive rate"),
                                    (ax_pr, "Recall", "Precision")):
            ax.set(xlim=(0, 1), ylim=(0, 1.02), xlabel=xlabel, ylabel=ylabel)
            ax.grid(alpha=0.22, linewidth=0.8)
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(loc="best", frameon=False)
        ax_combined.plot([0, 1], [0, 1], color="#777777", linestyle=":", linewidth=1.2,
                         label="Chance reference (ROC only)")
        ax_combined.set(
            xlim=(0, 1), ylim=(0, 1.02),
            xlabel="False-positive rate for ROC · Recall for PR",
            ylabel="True-positive rate for ROC · Precision for PR",
        )
        ax_combined.grid(alpha=0.22, linewidth=0.8)
        ax_combined.spines[["top", "right"]].set_visible(False)
        ax_combined.legend(loc="center left", bbox_to_anchor=(1.02, 0.5),
                           frameon=False, fontsize=10, ncol=1)
        fig_roc.suptitle(f"ROC curves by cohort · {target.replace('_', ' ')}", fontsize=18, y=0.99)
        fig_pr.suptitle(f"Precision–recall curves by cohort · {target.replace('_', ' ')}", fontsize=18, y=0.99)
        fig_combined.suptitle(f"ROC and PR overlay · {target.replace('_', ' ')}", fontsize=18, y=0.98)
        fig_combined.text(0.12, 0.92, "Solid lines: ROC (FPR vs TPR)  ·  Dashed lines: PR (recall vs precision)",
                          ha="left", va="center", fontsize=11)
        fig_roc.tight_layout(); fig_pr.tight_layout()
        fig_combined.subplots_adjust(left=0.12, right=0.70, bottom=0.13, top=0.87)
        safe_target = target.replace("/", "_").replace(" ", "_")
        for _, _, model_dir in models:
            out = model_dir / "plots" / "cohort_plots"
            out.mkdir(parents=True, exist_ok=True)
            _save_figure(fig_roc, out / f"{safe_target}_roc_overlay.png")
            _save_figure(fig_pr, out / f"{safe_target}_pr_overlay.png")
            _save_figure(fig_combined, out / f"{safe_target}_roc_auc_pr_overlay.png")
        plt.close(fig_roc); plt.close(fig_pr); plt.close(fig_combined)


def _log_plots_to_mlflow(run_dir: Path, plots_dir: Path) -> None:
    """Log generated plots to the corresponding existing MLflow run."""
    if not plots_dir.is_dir():
        return
    analysis_dir = run_dir.parent.parent
    config_path = analysis_dir / "training_config.json"
    if not config_path.is_file():
        return
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        tracking = config.get("tracking", {})
        # Training's read_config() derives the experiment from the analysis
        # directory at runtime, so the persisted JSON may still contain the
        # template value (for example ``bacthecom_modelling``).  Resolve the
        # name using the same rule here; otherwise plots can be generated but
        # attached to no run.
        analysis_name = re.sub(r"^\d{8}_", "", analysis_dir.name).strip()
        experiment_name = analysis_name or tracking.get("experiment") or "bacthecom_training"
        uri = os.environ.get("MLFLOW_TRACKING_URI", tracking.get("tracking_uri"))
        if not uri or not experiment_name:
            return
        from mlflow.tracking import MlflowClient
        client = MlflowClient(tracking_uri=str(uri))
        experiment = client.get_experiment_by_name(str(experiment_name))
        if experiment is None:
            return
        run_metadata = run_dir / "mlflow_run.json"
        run_id = None
        if run_metadata.is_file():
            run_id = json.loads(run_metadata.read_text(encoding="utf-8")).get("run_id")
        if not run_id:
            run_name = run_dir.name.replace("'", "\\'")
            matches = client.search_runs(
                [experiment.experiment_id],
                filter_string=f"tags.mlflow.runName = '{run_name}'",
                order_by=["attributes.start_time DESC"],
                max_results=10,
            )
            if not matches:
                return
            run_id = matches[0].info.run_id
        client.log_artifacts(str(run_id), str(plots_dir), artifact_path="plots")
        print(f"Logged plots to MLflow run {run_id}: {run_dir.name}")
    except Exception as exc:
        warnings.warn(f"Could not log plots to MLflow for {run_dir.name}: {exc}", RuntimeWarning)


def _plot_one_run(run_dir: Path, *, skip_shap: bool = False) -> bool:
    predictions_dir = run_dir / "predictions"
    summary_path = run_dir / "summary.json"
    metrics_path = run_dir / "metrics.json"
    if not summary_path.is_file():
        print(f"Skipping {run_dir}: missing summary.json")
        return False
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if metrics_path.is_file():
        metrics_document = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics_source = "training-generated metrics.json"
    else:
        # Older/completed runs may have persisted predictions before metrics.json
        # was introduced.  Compute metrics in memory so their plots remain
        # available; do not write metrics.json here because it is a training
        # artifact and should reflect the training-time calculation.
        metrics_document = {}
        metrics_source = "persisted predictions (plotting fallback)"
        print(f"Plotting {run_dir}: metrics.json missing; using {metrics_source}")
    target_type = summary.get("target_type", "binary")
    out = run_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    # The current trainer follows the classical three-part design:
    #   development: predictions from the final model fitted on development data
    #   validation:  out-of-fold predictions within development data
    #   test:        predictions from the untouched holdout
    # Keep the source metric keys used by the trainer (in_sample/training/test),
    # but use the clinically meaningful partition names for plot folders/files.
    def first_existing(*names: str) -> Path | None:
        return next((predictions_dir / name for name in names if (predictions_dir / name).is_file()), None)

    scopes = [
        (
            "development",
            first_existing("insample_predictions.csv", "insample_prediction.csv", "development_predictions.csv"),
            "Development",
            "in_sample",
            "metrics_development.png",
        ),
        (
            "validation",
            first_existing("oof_predictions.csv", "validation_predictions.csv", "training_predictions.csv"),
            "Validation (development OOF)",
            "training",
            "metrics_validation.png",
        ),
        (
            "test",
            first_existing("test_predictions.csv", "testing_predictions.csv"),
            "Test (untouched holdout)",
            "test",
            "metrics_test.png",
        ),
    ]

    for key, prediction_path, label, metric_key, metrics_filename in scopes:
        if prediction_path is None:
            print(f"Skipping {label} plots for {run_dir.name}: no compatible prediction file")
            continue
        frame = pd.read_csv(prediction_path)
        if not {"target", "prediction"} <= set(frame.columns):
            print(f"Skipping {label} plots for {run_dir.name}: invalid prediction columns")
            continue
        scope_out = out / key
        scope_out.mkdir(parents=True, exist_ok=True)
        stored = metrics_document.get(metric_key, {}).get("metrics")
        metrics = stored or prediction_metrics(frame, target_type)
        fold_overlays = []
        if target_type in {"binary", "conditional_binary"}:
            _classification_plots(frame, scope_out, label)
            _plot_prediction_density(frame, run_dir, scope_out, label)
        else:
            _regression_plots(frame, scope_out, label)
        _plot_metrics(metrics, scope_out, f"{label} metrics", metrics_filename, fold_overlays)
        if key in {"development", "validation", "test"}:
            if not skip_shap:
                _plot_shap(predictions_dir, scope_out, scope=key)
        if key == "validation":
            _plot_search_histories(predictions_dir, scope_out)
            if target_type in {"binary", "conditional_binary"}:
                _plot_youden_hospital_proportions(run_dir, predictions_dir, scope_out)
        elif key == "test" and target_type in {"binary", "conditional_binary"}:
            # Use test-set expression only when test-specific feature artifacts
            # were persisted; never reuse OOF features for test predictions.
            test_feature_dir = predictions_dir / "shap" / "shap_test"
            if not test_feature_dir.is_dir():
                test_feature_dir = predictions_dir / "shap_test"
            if (test_feature_dir / "shap_features.csv").is_file():
                _plot_youden_category_expression(
                    predictions_dir,
                    scope_out,
                    prediction_name=prediction_path.name,
                    feature_dir=test_feature_dir,
                )
    rendered = ", ".join(str(out / key) for key, path, *_ in scopes if path is not None)
    _log_plots_to_mlflow(run_dir, out)
    print(f"Created plots for {run_dir.name} in {rendered}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True, help="A model folder or a parent folder containing model subfolders")
    parser.add_argument("--skip-shap", action="store_true", help="Regenerate evaluation plots without recomputing SHAP figures")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    candidates = [root] if (root / "summary.json").is_file() else sorted(p for p in root.iterdir() if p.is_dir() and (p / "summary.json").is_file())
    if not candidates:
        parser.error(f"No model folders with summary.json found under {root}")
    failures = 0
    for run_dir in candidates:
        try:
            _plot_one_run(run_dir, skip_shap=args.skip_shap)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            print(f"Plotting failed for {run_dir.name}: {exc}")
            failures += 1
    if not (root / "summary.json").is_file():
        _plot_best_model_overlays(root)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())

