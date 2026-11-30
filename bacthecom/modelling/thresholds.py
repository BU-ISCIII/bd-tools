"""Select and score binary decision thresholds from cross-fitted probabilities."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import confusion_matrix


def binary_metrics(y_true, scores, threshold):
    y = np.asarray(y_true, dtype=int)
    score = np.asarray(scores, dtype=float)
    cutoff = np.asarray(threshold, dtype=float)
    if cutoff.ndim == 0:
        cutoff = np.full(len(score), float(cutoff))
    if cutoff.ndim != 1 or len(cutoff) != len(score):
        raise ValueError("threshold must be a scalar or one cutoff per score")
    prediction = (score >= cutoff).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, prediction, labels=[0, 1]).ravel()
    precision = float(tp / (tp + fp)) if tp + fp else 0.0
    recall = float(tp / (tp + fn)) if tp + fn else 0.0
    specificity = float(tn / (tn + fp)) if tn + fp else 0.0
    f1 = float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0
    return {
        "threshold": float(np.median(cutoff)),
        "threshold_min": float(np.min(cutoff)),
        "threshold_max": float(np.max(cutoff)),
        "n": int(len(y)),
        "positive_count": int(y.sum()),
        "prevalence": float(y.mean()) if len(y) else float("nan"),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "accuracy": float((tp + tn) / len(y)) if len(y) else float("nan"),
        "precision": precision, "recall": recall, "specificity": specificity,
        "f1": f1,
    }


def select_thresholds(y_true, scores, target_recall=0.80):
    """Choose Youden, F1-maximizing and recall-constrained thresholds.

    Ties for Youden and F1 prefer the higher decision threshold; F1 ties then
    prefer higher precision.
    For a requested recall, choose the highest threshold whose empirical recall
    meets or exceeds the target, which maximizes precision among such cutoffs.
    """
    y = np.asarray(y_true, dtype=int)
    score = np.asarray(scores, dtype=float)
    if y.ndim != 1 or score.ndim != 1 or len(y) != len(score) or not len(y):
        raise ValueError("Threshold selection requires equally sized, nonempty vectors")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(score).all():
        raise ValueError("Threshold selection requires binary labels and finite scores")
    if not 0 < float(target_recall) <= 1:
        raise ValueError("target_recall must be in (0, 1]")
    if not (y == 1).any():
        raise ValueError("Cannot select a positive-class threshold without positive examples")
    if not (y == 0).any():
        raise ValueError("Youden selection requires both positive and negative examples")

    best_f1 = None
    best_youden = None
    recall_candidates = []
    thresholds = np.append(np.unique(score), np.nextafter(np.max(score), np.inf))
    for threshold in thresholds:
        metrics = binary_metrics(y, score, threshold)
        key = (metrics["f1"], metrics["precision"], float(threshold))
        if best_f1 is None or key > best_f1[0]:
            best_f1 = (key, metrics)
        youden_j = metrics["recall"] + metrics["specificity"] - 1.0
        metrics["youden_j"] = youden_j
        youden_key = (youden_j, float(threshold))
        if best_youden is None or youden_key > best_youden[0]:
            best_youden = (youden_key, metrics)
        if metrics["recall"] >= target_recall:
            recall_candidates.append(metrics)
    if not recall_candidates:
        raise ValueError(f"No threshold achieved requested recall {target_recall:g}")
    recall_choice = max(recall_candidates, key=lambda item: item["threshold"])
    return {
        "youden": best_youden[1],
        "optimal_f1": best_f1[1],
        "target_recall": {
            **recall_choice,
            "requested_recall": float(target_recall),
        },
    }
