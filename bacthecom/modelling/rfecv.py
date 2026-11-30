"""Patient-grouped recursive feature elimination and fold construction."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, mean_absolute_error
from sklearn.model_selection import StratifiedGroupKFold

from .model_pipeline import build_pipeline, candidate_columns
from .reporting import log_progress


def _strata(y, cohorts=None, task_type="binary", max_bins=5):
    y = pd.Series(y).reset_index(drop=True)
    hospital = (pd.Series("all", index=y.index) if cohorts is None else
                pd.Series(cohorts).reset_index(drop=True).astype("string").fillna("<missing>"))
    if task_type in {"binary", "conditional_binary"}:
        target = y.astype("string").fillna("<missing>")
    else:
        target = pd.Series(index=y.index, dtype="string")
        for _, indices in hospital.groupby(hospital, sort=False).groups.items():
            pos = list(indices)
            values = y.iloc[pos]
            bins = min(max_bins, int(values.nunique()))
            if bins < 2:
                target.iloc[pos] = "0"
            else:
                labels = pd.qcut(values.rank(method="first"), q=bins, labels=False, duplicates="drop")
                target.iloc[pos] = labels.astype(str).to_numpy()
    return (hospital.astype(str) + "::" + target.astype(str)).astype("category")


def grouped_folds(X, y, groups, n_splits, seed, cohorts=None, task_type="binary"):
    """Patient grouped folds balanced across target and hospital strata."""
    strata = _strata(y, cohorts, task_type)
    group_counts = pd.DataFrame({"group": pd.Series(groups).reset_index(drop=True),
                                 "stratum": strata}).groupby("stratum")["group"].nunique()
    max_folds = min(n_splits, int(group_counts.min()))
    for count in range(max_folds, 1, -1):
        folds = list(StratifiedGroupKFold(count, shuffle=True, random_state=seed).split(X, strata, groups))
        if task_type not in {"binary", "conditional_binary"} or all(
            y.iloc[train].nunique() == y.iloc[valid].nunique() == 2 for train, valid in folds
        ):
            return folds
    raise ValueError("Insufficient independent patient groups in target/hospital strata for grouped CV")


def cross_validation_folds(X, y, groups, task_type, n_splits, seed, cohorts=None):
    return grouped_folds(X, y, groups, n_splits, seed, cohorts, task_type)


def select_features(X, y, groups, cfg, run, params, cohorts=None, *,
                    initial_state=None, progress_callback=None):
    settings = cfg["rfecv"]
    columns = candidate_columns(
        X, run["benchmark"], cfg["group_columns"], cfg.get("feature_exclusion_patterns", [])
    )
    minimum = min(settings["min_features_to_select"], len(columns))
    task_type = run["benchmark"]["target"]["task_type"]
    folds = cross_validation_folds(X, y, groups, task_type, settings["cv_splits"], run["seed"], cohorts)
    metric = "average_precision" if task_type == "binary" else "neg_mean_absolute_error"
    if initial_state:
        if initial_state.get("done"):
            return initial_state["best_columns"], initial_state["history"]
        history = initial_state["history"]
        columns = initial_state["columns"]
        previous_columns = initial_state["previous_columns"]
        previous_score = initial_state["previous_score"]
        best_score = -np.inf if initial_state["best_score"] is None else initial_state["best_score"]
        best_columns = initial_state["best_columns"]
        step = initial_state["step"]
    else:
        history, previous_columns, previous_score = [], None, None
        best_score, best_columns, step = -np.inf, columns[:], 0

    while True:
        if progress_callback:
            progress_callback({
                "phase": "start", "step": step, "n_features": len(columns),
                "state": {
                    "history": history, "columns": columns,
                    "previous_columns": previous_columns, "previous_score": previous_score,
                    "best_score": best_score if np.isfinite(best_score) else None,
                    "best_columns": best_columns, "step": step,
                },
            })
        scores, importances = [], []
        for fold_number, (train, valid) in enumerate(folds, start=1):
            log_progress(
                f"RFECV {run['name']} step {step + 1}: fold {fold_number}/{len(folds)} fitting"
            )
            pipeline = build_pipeline(X.iloc[train], run, cfg, columns, params, y.iloc[train])
            pipeline.fit(X.iloc[train], y.iloc[train])
            prediction = (pipeline.predict_proba(X.iloc[valid])[:, 1] if task_type == "binary"
                          else pipeline.predict(X.iloc[valid]))
            score = (average_precision_score(y.iloc[valid], prediction) if task_type == "binary"
                     else -mean_absolute_error(y.iloc[valid], prediction))
            scores.append(float(score))
            log_progress(
                f"RFECV {run['name']} step {step + 1}: fold {fold_number}/{len(folds)} "
                f"score={float(score):.6f}"
            )
            if len(columns) > minimum:
                log_progress(
                    f"RFECV {run['name']} step {step + 1}: fold {fold_number}/{len(folds)} "
                    f"computing permutation importance for {len(columns)} features"
                )
                importance = permutation_importance(
                    pipeline, X.iloc[valid][columns], y.iloc[valid], scoring=metric,
                    n_repeats=settings["permutation_repeats"], random_state=run["seed"], n_jobs=1,
                )
                importances.append(importance.importances_mean)
                log_progress(
                    f"RFECV {run['name']} step {step + 1}: fold {fold_number}/{len(folds)} "
                    "permutation importance complete"
                )

        mean_score = float(np.mean(scores))
        removed = [] if previous_columns is None else [column for column in previous_columns if column not in columns]
        history.append({
            "step": step, "n_features": len(columns), "columns": columns[:],
            "removed_features": removed,
            "removed_feature": removed[0] if len(removed) == 1 else None,
            "removed_feature_count": len(removed),
            "metric": {"name": metric, "mean": mean_score, "folds": scores},
            "metric_delta_from_previous": None if previous_score is None else mean_score - previous_score,
            "fold_scores": scores, "mean_score": mean_score,
        })
        if mean_score >= best_score:
            best_score, best_columns = mean_score, columns[:]
        if len(columns) == minimum:
            if progress_callback:
                progress_callback({
                    "history": history, "columns": columns, "previous_columns": previous_columns,
                    "previous_score": previous_score,
                    "best_score": best_score if np.isfinite(best_score) else None,
                    "best_columns": best_columns, "step": step, "done": True,
                })
            break
        remove_count = min(
            len(columns) - minimum, max(1, int(np.ceil(len(columns) * settings["step_fraction"])))
        )
        remove = set(np.argsort(np.mean(importances, axis=0), kind="stable")[:remove_count])
        previous_columns, previous_score = columns[:], mean_score
        columns = [column for index, column in enumerate(columns) if index not in remove]
        step += 1
        if progress_callback:
            progress_callback({
                "history": history, "columns": columns, "previous_columns": previous_columns,
                "previous_score": previous_score,
                "best_score": best_score if np.isfinite(best_score) else None,
                "best_columns": best_columns, "step": step,
            })
    return best_columns, history
