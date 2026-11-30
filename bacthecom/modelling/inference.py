"""Load a completed full-data model and predict from a raw cohort CSV."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd


def predict(run_dir, csv, output):
    run_dir = Path(run_dir)
    if not (run_dir / "COMPLETE.json").is_file():
        raise ValueError(f"Run is not marked complete: {run_dir}")
    metadata = json.loads((run_dir / "run_config.json").read_text())
    run, cfg = metadata["run"], metadata["configuration"]
    model = joblib.load(run_dir / "full_model.joblib")
    frame = pd.read_csv(csv, dtype={"record_id": str, "episode_id": str}, low_memory=False)
    from bacthecom.episode_identity import EPISODE_KEYS, add_episode_id, attach_episode_ids

    if "episode_id" in frame or set(EPISODE_KEYS).issubset(frame.columns):
        frame = add_episode_id(frame, required=True)
    from .data import population_mask

    frame = frame.loc[population_mask(frame, run)].copy()
    if frame.empty:
        raise ValueError(f"Prediction input has no rows for hospital {run['benchmark']['hospital']!r}")
    prediction = (
        model.predict_proba(frame)[:, 1]
        if run["benchmark"]["target"]["task_type"] == "binary"
        else model.predict(frame)
    )
    result = pd.DataFrame({"row_index": frame.index, "prediction": prediction})
    if run["benchmark"]["target"]["task_type"] == "binary":
        result["threshold_0_5"] = 0.5
        result["prediction_label_0_5"] = (prediction >= 0.5).astype(int)
        fixed_threshold = cfg["training"].get("threshold")
        if fixed_threshold is not None:
            fixed_threshold = float(fixed_threshold)
            result["threshold_fixed"] = fixed_threshold
            result["prediction_label"] = (prediction >= fixed_threshold).astype(int)
        thresholds_path = run_dir / "predictions" / "thresholds.json"
        if thresholds_path.is_file():
            thresholds = json.loads(thresholds_path.read_text())
            f1_threshold = float(thresholds["optimal_f1"]["threshold"])
            recall_threshold = float(thresholds["target_recall"]["threshold"])
            if "youden" in thresholds:
                youden_threshold = float(thresholds["youden"]["threshold"])
                result["threshold_youden"] = youden_threshold
                result["prediction_label_youden"] = (prediction >= youden_threshold).astype(int)
            result["threshold_optimal_f1"] = f1_threshold
            result["prediction_label_optimal_f1"] = (prediction >= f1_threshold).astype(int)
            result["threshold_target_recall"] = recall_threshold
            result["prediction_label_target_recall"] = (prediction >= recall_threshold).astype(int)
    for column in dict.fromkeys([*cfg.get("group_columns", []), *EPISODE_KEYS, "episode_id"]):
        if column in frame:
            result[column] = frame[column].to_numpy()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    attach_episode_ids(result, frame).to_csv(output, index=False)

