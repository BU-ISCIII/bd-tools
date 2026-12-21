"""Grouped cross-validation and Optuna hyperparameter search."""
from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import average_precision_score, mean_absolute_error

from bacthecom.ml_benchmark.models import get_model_registry

from .model_pipeline import build_pipeline, candidate_columns
from .data import hospital_column
from .reporting import (
    log_pipeline_trace, log_progress, save_fold_assignments, save_fold_balance, save_json,
    save_threshold_variants,
)
from .preprocessing_audit import save_preprocessing_audit
from .rfecv import cross_validation_folds, select_features
from .thresholds import select_thresholds


@contextmanager
def _optuna_initialization_lock(database: Path):
    """Serialize Optuna schema/study initialization across Slurm workers."""
    import fcntl

    database.parent.mkdir(parents=True, exist_ok=True)
    lock_path = database.with_name(f"{database.name}.init.lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _shared_optuna_storage(cfg, output_dir: Path, run_name: str):
    """Return shared per-analysis Optuna storage and a compatibility link."""
    configured = cfg.get("optuna", {}).get("storage_path")
    database = Path(configured) if configured else output_dir / "optuna.db"
    database = database if database.is_absolute() else Path.cwd() / database
    database.parent.mkdir(parents=True, exist_ok=True)
    compatibility_path = output_dir / "optuna.db"
    if not compatibility_path.exists():
        try:
            compatibility_path.symlink_to(os.path.relpath(database, output_dir))
        except OSError:
            pass
    storage_url = "sqlite:///" + str(database)
    with _optuna_initialization_lock(database):
        storage = optuna.storages.RDBStorage(
            url=storage_url,
            engine_kwargs={"connect_args": {"timeout": 60}},
        )
    configured_name = cfg.get("optuna", {}).get("study_name", "run_name")
    study_name = run_name if configured_name == "run_name" else str(configured_name)
    return storage, study_name, database


def _fingerprint(X, y, groups, cohorts, cfg, run, params):
    digest = hashlib.sha256(json.dumps({
        "schema": 1,
        "run": run,
        "params": params,
        "rfecv": cfg["rfecv"],
        "group_columns": cfg["group_columns"],
        "feature_exclusion_patterns": cfg.get("feature_exclusion_patterns", []),
        "benchmark_pipeline": cfg.get("benchmark_pipeline", {}),
        "training": {"n_cpus": cfg["training"].get("n_cpus")},
        "optuna": {"cv_splits": cfg.get("optuna", {}).get("cv_splits", 3)},
    }, sort_keys=True, default=str).encode("utf-8"))
    for value in (X, y, groups, cohorts):
        if value is not None:
            hashed = pd.util.hash_pandas_object(value, index=True).to_numpy()
            digest.update(hashed.tobytes())
    return digest.hexdigest()


def optimize(X, y, groups, cfg, run, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    training = cfg["training"]
    optuna_cfg = cfg.get("optuna", {})
    baseline = run["benchmark"].get("model_parameter_overrides", {})
    task_type = run["benchmark"]["target"]["task_type"]
    hospital_col = hospital_column(run["benchmark"])
    cohorts = X[hospital_col] if hospital_col in X.columns else None
    folds = cross_validation_folds(
        X, y, groups, task_type, optuna_cfg.get("cv_splits", 3), run["seed"], cohorts
    )

    mode = cfg.get("perform_rfecv", "nested")
    if mode is True:
        mode = "nested"
    perform_rfecv = mode != False
    run_full_rfecv = mode == "nested"
    candidate_features = None
    if not perform_rfecv or mode == "grouped":
        candidate_features = candidate_columns(
            X, run["benchmark"], cfg["group_columns"], cfg.get("feature_exclusion_patterns", [])
        )

    progress_path = output_dir / "rfecv_history.json"
    fingerprint = _fingerprint(X, y, groups, cohorts, cfg, run, baseline)
    if perform_rfecv and progress_path.exists():
        progress = json.loads(progress_path.read_text(encoding="utf-8"))
        if progress.get("fingerprint") != fingerprint:
            raise ValueError(
                f"RFECV checkpoint does not match current data/config for {run['name']}; "
                "move the old output directory before retrying"
            )
    elif perform_rfecv:
        progress = {"schema_version": 1, "fingerprint": fingerprint, "outer_folds": {}}
    else:
        progress = {}

    # Feature selection stays inside each outer validation fold.
    fold_selections, fold_histories = [], {}
    for fold_index, (train, _) in enumerate(folds):
        key = f"fold_{fold_index}"
        if not perform_rfecv:
            fold_selections.append(candidate_features[:])
            fold_histories[key] = {"enabled": False, "selected_features": candidate_features[:]}
            continue
        saved_fold = progress["outer_folds"].get(key, {})
        if "selected_features" in saved_fold and "history" in saved_fold:
            columns, history = saved_fold["selected_features"], saved_fold["history"]
            log_progress(f"RFECV {run['name']} outer fold {fold_index + 1}/{len(folds)} resumed from checkpoint")
        else:
            log_progress(f"RFECV {run['name']} outer fold {fold_index + 1}/{len(folds)}")
            initial_state = saved_fold.get("state")

            def save_fold_state(state, key=key, fold_index=fold_index):
                if state.get("phase") == "start":
                    progress["outer_folds"][key] = {"state": state["state"]}
                    save_json(progress_path, progress)
                    log_progress(
                        f"RFECV {run['name']} outer fold {fold_index + 1}/{len(folds)} "
                        f"step {state['step'] + 1}: fitting {state['n_features']} features"
                    )
                    return
                progress["outer_folds"][key] = {"state": state}
                save_json(progress_path, progress)
                record = state["history"][-1]
                log_progress(
                    f"RFECV {run['name']} outer fold {fold_index + 1}/{len(folds)}: "
                    f"{record['n_features']} features, score={record['mean_score']:.6f}"
                )

            columns, history = select_features(
                X.iloc[train], y.iloc[train], groups.iloc[train], cfg, run, baseline,
                None if cohorts is None else cohorts.iloc[train],
                initial_state=initial_state, progress_callback=save_fold_state,
            )
            progress["outer_folds"][key] = {
                "selected_features": columns, "history": history,
            }
            save_json(progress_path, progress)
        fold_selections.append(columns)
        fold_histories[key] = history
        save_json(output_dir / "fold_rfecv.json", {
            "schema_version": 2,
            "metric": "average_precision" if task_type == "binary" else "neg_mean_absolute_error",
            "description": "Feature selection fitted inside each outer training fold",
            "folds": fold_histories,
        })
    if not perform_rfecv:
        save_json(progress_path, {
            "schema_version": 3,
            "rfecv_enabled": False,
            "selected_features": candidate_features,
            "description": "RFECV disabled; all candidate features were used",
        })
    elif mode == "grouped":
        counts = pd.Series(0, index=candidate_features, dtype=int)
        for selected in fold_selections:
            counts.loc[selected] += 1
        minimum_votes = (len(fold_selections) + 1) // 2
        grouped_features = [
            column for column in candidate_features if counts[column] >= minimum_votes
        ]
        if not grouped_features:
            grouped_features = fold_selections[0][:]
        candidate_features = grouped_features
        save_json(progress_path, {
            "schema_version": 3,
            "rfecv_enabled": True,
            "rfecv_mode": "grouped",
            "selected_features": grouped_features,
            "feature_votes": counts.to_dict(),
            "description": "RFECV fitted in grouped CV folds; final features use majority vote",
        })
    save_fold_assignments(output_dir / "cv_folds.csv", folds, X)
    save_fold_balance(output_dir / "fold_balance.csv", folds, X, y, groups, cohorts)

    model_spec = get_model_registry()[run["algorithm"]]

    def objective(trial):
        log_progress(
            f"Optuna {run['name']}: trial {trial.number + 1}/{training['n_trials']} started"
        )
        params = dict(baseline)
        params.update(model_spec.suggest_params(trial, task_type))
        scores = []
        for fold_index, (train, valid) in enumerate(folds):
            pipeline = build_pipeline(X.iloc[train], run, cfg, fold_selections[fold_index], params, y.iloc[train])
            fit_context = (
                f"Optuna {run['name']} trial={trial.number + 1} "
                f"fold={fold_index + 1}/{len(folds)}"
            )
            log_progress(f"{fit_context} MODEL fit start: rows={len(train)}, features={len(fold_selections[fold_index])}")
            pipeline.fit(X.iloc[train], y.iloc[train])
            log_pipeline_trace(pipeline, fit_context, rows=len(train))
            prediction = (pipeline.predict_proba(X.iloc[valid])[:, 1] if task_type == "binary"
                          else pipeline.predict(X.iloc[valid]))
            score = (average_precision_score(y.iloc[valid], prediction) if task_type == "binary"
                     else -mean_absolute_error(y.iloc[valid], prediction))
            scores.append(float(score))
            trial.report(float(np.mean(scores)), fold_index + 1)
            if fold_index + 1 < len(folds) and trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("model_params", params)
        trial.set_user_attr("fold_scores", scores)
        return float(np.mean(scores))

    storage, study_name, database = _shared_optuna_storage(cfg, output_dir, run["name"])
    with _optuna_initialization_lock(database):
        study = optuna.create_study(
            direction="maximize", storage=storage,
            study_name=study_name,
            load_if_exists=True,
            sampler=optuna.samplers.TPESampler(seed=run["seed"]),
            pruner=(optuna.pruners.MedianPruner(
                n_startup_trials=training.get("pruning_startup_trials", 5),
                n_warmup_steps=training.get("pruning_min_folds", 2),
            ) if training.get("pruning", True) else optuna.pruners.NopPruner()),
        )
    if baseline and not study.get_trials(deepcopy=False):
        study.enqueue_trial(baseline)

    # A hard-killed worker can leave a trial marked RUNNING in SQLite. This run
    # owns the study directory, so mark those attempts failed before continuing.
    for trial in study.get_trials(deepcopy=False):
        if trial.state == optuna.trial.TrialState.RUNNING:
            study.tell(trial.number, state=optuna.trial.TrialState.FAIL)

    def progress_callback(current_study, trial):
        log_progress(
            f"Optuna {run['name']}: trial {trial.number + 1}/{training['n_trials']} "
            f"state={trial.state.name} value={trial.value}"
        )

    attempted_trials = sum(
        trial.state != optuna.trial.TrialState.WAITING
        for trial in study.get_trials(deepcopy=False)
    )
    trials_before = len(study.trials)
    optimize_started = time.monotonic()
    study.optimize(
        objective, n_trials=max(0, training["n_trials"] - attempted_trials),
        timeout=training.get("timeout_seconds"),
        callbacks=[progress_callback],
    )
    optimize_elapsed = time.monotonic() - optimize_started
    attempted_after = sum(
        trial.state != optuna.trial.TrialState.WAITING
        for trial in study.get_trials(deepcopy=False)
    )
    if not study.best_trials:
        raise RuntimeError(f"No completed Optuna trial for {run['name']} ({output_dir})")

    params = study.best_trial.user_attrs["model_params"]
    # Save fold-held-out predictions for performance plots. Use feature
    # selection fitted inside each outer training fold, never the all-data list.
    oof_prediction = np.full(len(X), np.nan, dtype=float)
    oof_fold = np.full(len(X), -1, dtype=int)
    for fold_index, (train, valid) in enumerate(folds):
        pipeline = build_pipeline(X.iloc[train], run, cfg, fold_selections[fold_index], params, y.iloc[train])
        fit_context = f"OOF refit {run['name']} fold={fold_index + 1}/{len(folds)}"
        log_progress(f"{fit_context} MODEL fit start: rows={len(train)}, features={len(fold_selections[fold_index])}")
        pipeline.fit(X.iloc[train], y.iloc[train])
        log_pipeline_trace(pipeline, fit_context, rows=len(train))
        save_preprocessing_audit(
            pipeline, X.iloc[train],
            output_dir / "preprocessing_audit" / f"oof_fold_{fold_index}",
            groups=groups.iloc[train],
            transform_frames={"validation": X.iloc[valid]},
        )
        oof_prediction[valid] = (
            pipeline.predict_proba(X.iloc[valid])[:, 1]
            if task_type == "binary" else pipeline.predict(X.iloc[valid])
        )
        oof_fold[valid] = fold_index
    if np.isnan(oof_prediction).any() or (oof_fold < 0).any():
        raise RuntimeError("Grouped CV did not produce an out-of-fold prediction for every row")
    from bacthecom.episode_identity import EPISODE_KEYS, attach_episode_ids
    oof_frame = pd.DataFrame({
        "row_index": X.index,
        "target": y.to_numpy(),
        "prediction": oof_prediction,
        "fold": oof_fold,
    })
    if task_type == "binary":
        oof_frame["threshold_0_5"] = 0.5
        oof_frame["prediction_label_0_5"] = (oof_prediction >= 0.5).astype(int)
        selected_thresholds = select_thresholds(
            y.to_numpy(), oof_prediction,
            target_recall=cfg["threshold_selection"]["target_recall"],
        )
        f1_threshold = selected_thresholds["optimal_f1"]["threshold"]
        recall_threshold = selected_thresholds["target_recall"]["threshold"]
        youden_threshold = selected_thresholds["youden"]["threshold"]
        fixed_threshold = training.get("threshold")
        if fixed_threshold is not None:
            fixed_threshold = float(fixed_threshold)
            oof_frame["threshold_fixed"] = fixed_threshold
            oof_frame["prediction_label"] = (oof_prediction >= fixed_threshold).astype(int)
        oof_frame["threshold_optimal_f1"] = f1_threshold
        oof_frame["prediction_label_optimal_f1"] = (oof_prediction >= f1_threshold).astype(int)
        oof_frame["threshold_youden"] = youden_threshold
        oof_frame["prediction_label_youden"] = (oof_prediction >= youden_threshold).astype(int)
        oof_frame["threshold_target_recall"] = recall_threshold
        oof_frame["prediction_label_target_recall"] = (oof_prediction >= recall_threshold).astype(int)
        save_json(output_dir / "thresholds.json", {
            "schema_version": 1,
            "threshold_source": "pooled_grouped_oof_on_training_data",
            "thresholds_are_for_deployment": True,
            "independent_performance_estimate": False,
            "fixed": None if fixed_threshold is None else {"threshold": fixed_threshold},
            "threshold_0_5": {"threshold": 0.5},
            "youden": selected_thresholds["youden"],
            "optimal_f1": selected_thresholds["optimal_f1"],
            "target_recall": selected_thresholds["target_recall"],
            "selection_note": (
                "Thresholds are fitted from training OOF scores. Use nested_oof_predictions.csv "
                "for threshold performance estimates when nested evaluation is enabled."
            ),
        })
    for column in dict.fromkeys([*EPISODE_KEYS, "episode_id"]):
        if column in X:
            oof_frame[column] = X[column].to_numpy()
    attach_episode_ids(oof_frame, X).to_csv(output_dir / "oof_predictions.csv", index=False)
    if task_type == "binary":
        save_threshold_variants(output_dir / "oof_predictions.csv", oof_frame,
                                json.loads((output_dir / "thresholds.json").read_text()))

    if not run_full_rfecv:
        columns = candidate_features[:]
        history = []
        saved_full = {}
    else:
        full_fingerprint = _fingerprint(X, y, groups, cohorts, cfg, run, params)
        saved_full = progress.get("full_rfecv", {})
        if saved_full and saved_full.get("fingerprint") != full_fingerprint:
            saved_full = {}

    def save_full_state(state):
        if state.get("phase") == "start":
            progress["full_rfecv"] = {
                "fingerprint": full_fingerprint, "state": state["state"],
            }
            save_json(progress_path, progress)
            log_progress(
                f"RFECV {run['name']} full data step {state['step'] + 1}: "
                f"fitting {state['n_features']} features"
            )
            return
        progress["full_rfecv"] = {"fingerprint": full_fingerprint, "state": state}
        save_json(progress_path, progress)
        record = state["history"][-1]
        log_progress(
            f"RFECV {run['name']} full data: {record['n_features']} features, "
            f"score={record['mean_score']:.6f}"
        )

    if run_full_rfecv:
        columns, history = select_features(
            X, y, groups, cfg, run, params, cohorts,
            initial_state=saved_full.get("state"), progress_callback=save_full_state,
        )
    metric = "average_precision" if task_type == "binary" else "neg_mean_absolute_error"
    rfecv_report = {
        "schema_version": 2, "metric": metric, "selected_features": columns,
        "best_score": (float(max(item["mean_score"] for item in history)) if history else None),
        "history": history,
    }
    save_json(progress_path, {
        **progress, "schema_version": 2, "metric": metric,
        "rfecv_enabled": perform_rfecv,
        "rfecv_mode": mode,
        "full_data": rfecv_report,
        "description": (
            "Grouped RFECV histories for outer folds and final full-data selection"
            if run_full_rfecv else
            "RFECV fitted in grouped CV folds; final features use majority vote"
            if mode == "grouped" else "RFECV disabled; all candidate features were used"
        ),
    })
    save_json(output_dir / "optimization_summary.json", {
        "objective": metric, "best_cv_score": study.best_value, "best_params": params,
        "trial_states": dict(pd.Series([trial.state.name for trial in study.trials]).value_counts().items()),
        "n_trials": len(study.trials),
        "requested_trials": int(training["n_trials"]),
        "trials_before_this_call": int(trials_before),
        "trials_added_this_call": int(len(study.trials) - trials_before),
        "timeout_seconds": training.get("timeout_seconds"),
        "optuna_elapsed_seconds": float(optimize_elapsed),
        "timeout_scope": "study.optimize only; RFECV and OOF refits are not included",
        "termination_reason": (
            "trial_limit_reached"
            if attempted_after >= training["n_trials"]
            else "timeout_reached"
            if training.get("timeout_seconds") is not None
            else "study_stopped_before_trial_limit"
        ),
        "feature_selection": (
            "Grouped RFECV in outer folds; final RFECV uses tuned parameters"
            if mode == "nested" else
            "Grouped CV RFECV with majority-vote final features"
            if mode == "grouped" else "Disabled; all candidate features used"
        ),
        "benchmark_parameter_overrides": baseline,
    })
    study.trials_dataframe().to_csv(output_dir / "trials.csv", index=False)
    log_progress(f"Final fit {run['name']} MODEL fit start: rows={len(X)}, features={len(columns)}")
    final_pipeline = build_pipeline(X, run, cfg, columns, params, y).fit(X, y)
    log_pipeline_trace(final_pipeline, f"Final fit {run['name']}", rows=len(X))
    save_preprocessing_audit(
        final_pipeline, X, output_dir / "preprocessing_audit" / "final_full_fit",
        groups=groups,
    )
    return final_pipeline, params

