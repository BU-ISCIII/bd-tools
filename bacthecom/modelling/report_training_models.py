#!/usr/bin/env python3
"""Rank completed full-data training runs by cohort and target."""
import argparse
import csv
import json
import math
import shutil
import re
from pathlib import Path


def read_json(path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def binary_calibration(predictions_path):
    """Summarize OOF risk calibration and return equal-count calibration bins."""
    if not predictions_path.is_file():
        return {"prevalence": "", "mean_predicted_probability": "",
                "observed_mortality": "", "brier_score": ""}, []
    observations = []
    with predictions_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            value = row.get("target", "").strip()
            prediction = row.get("prediction", "").strip()
            if not value:
                continue
            try:
                target, score = float(value), float(prediction)
                if target in (0.0, 1.0) and math.isfinite(score):
                    observations.append((min(1.0, max(0.0, score)), int(target)))
            except ValueError:
                continue
    if not observations:
        return {"prevalence": "", "mean_predicted_probability": "",
                "observed_mortality": "", "brier_score": ""}, []
    count = len(observations)
    mean_score = sum(score for score, _ in observations) / count
    observed = sum(target for _, target in observations) / count
    brier = sum((score - target) ** 2 for score, target in observations) / count
    stats = {"prevalence": observed, "mean_predicted_probability": mean_score,
             "observed_mortality": observed, "brier_score": brier}
    ordered = sorted(observations)
    n_bins = min(10, count)
    bins = []
    z = 1.96
    for index in range(n_bins):
        start, stop = index * count // n_bins, (index + 1) * count // n_bins
        batch = ordered[start:stop]
        n_bin = len(batch)
        observed_bin = sum(target for _, target in batch) / n_bin
        predicted_bin = sum(score for score, _ in batch) / n_bin
        denominator = 1 + z * z / n_bin
        center = (observed_bin + z * z / (2 * n_bin)) / denominator
        half_width = z * math.sqrt(observed_bin * (1 - observed_bin) / n_bin + z * z / (4 * n_bin * n_bin)) / denominator
        bins.append({
            "bin": index + 1, "n": n_bin,
            "mean_predicted_probability": predicted_bin,
            "observed_mortality": observed_bin,
            "observed_mortality_ci_lower": max(0.0, center - half_width),
            "observed_mortality_ci_upper": min(1.0, center + half_width),
        })
    return stats, bins


def nested_oof_operating_point(predictions_path, target_recall=0.8):
    """Return FN/FP-first operating-point statistics from nested OOF rows.

    The label column is produced inside each outer fold using the threshold
    selected from that fold's inner OOF data. This keeps the operating point
    evaluation out-of-sample with respect to model and threshold selection.
    """
    empty = {
        "fn": "", "fp": "", "tn": "", "tp": "", "positive_support": "",
        "negative_support": "", "fn_rate": "", "fp_rate": "",
        "sensitivity": "", "roc_auc_oof": "", "average_precision_oof": "",
        "brier_score_oof": "", "threshold_median": "", "operating_point": "",
    }
    if not predictions_path.is_file():
        return empty
    rows = []
    with predictions_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            try:
                target = int(float(row.get("target", "")))
                score = float(row.get("prediction", ""))
                predicted = int(float(row.get("prediction_label_target_recall", "")))
                threshold = float(row.get("threshold_target_recall", ""))
            except (TypeError, ValueError):
                continue
            if target not in (0, 1) or predicted not in (0, 1):
                continue
            if math.isfinite(score):
                rows.append((target, score, predicted, threshold))
    if not rows:
        return empty
    positive = sum(target for target, _, _, _ in rows)
    negative = len(rows) - positive
    tn = sum(target == 0 and predicted == 0 for target, _, predicted, _ in rows)
    fp = sum(target == 0 and predicted == 1 for target, _, predicted, _ in rows)
    fn = sum(target == 1 and predicted == 0 for target, _, predicted, _ in rows)
    tp = sum(target == 1 and predicted == 1 for target, _, predicted, _ in rows)
    scores = sorted((score, target) for target, score, _, _ in rows)
    # Rank-based metrics are calculated without requiring sklearn in the
    # reporting script. AP uses the standard precision-at-positive ranks.
    positives_seen = 0
    precision_sum = 0.0
    for rank, (_, target) in enumerate(sorted(scores, reverse=True), start=1):
        if target == 1:
            positives_seen += 1
            precision_sum += positives_seen / rank
    ap = precision_sum / positive if positive else float("nan")
    n_positive_pairs = positive * negative
    # Mann-Whitney rank formulation of ROC-AUC, including average ranks for
    # tied scores, which is linearithmic rather than quadratic in row count.
    ordered = sorted((score, target) for target, score, _, _ in rows)
    positive_rank_sum = 0.0
    rank = 1
    index = 0
    while index < len(ordered):
        stop = index + 1
        while stop < len(ordered) and ordered[stop][0] == ordered[index][0]:
            stop += 1
        average_rank = (rank + rank + stop - index - 1) / 2.0
        positive_rank_sum += average_rank * sum(target == 1 for _, target in ordered[index:stop])
        rank += stop - index
        index = stop
    roc_auc = ((positive_rank_sum - positive * (positive + 1) / 2.0) /
               n_positive_pairs if n_positive_pairs else float("nan"))
    brier = sum((score - target) ** 2 for target, score, _, _ in rows) / len(rows)
    return {
        "fn": fn, "fp": fp, "tn": tn, "tp": tp,
        "positive_support": positive, "negative_support": negative,
        "fn_rate": fn / positive if positive else float("nan"),
        "fp_rate": fp / negative if negative else float("nan"),
        "sensitivity": tp / positive if positive else float("nan"),
        "roc_auc_oof": roc_auc, "average_precision_oof": ap,
        "brier_score_oof": brier,
        "threshold_median": sorted(threshold for *_, threshold in rows)[len(rows) // 2],
        "operating_point": f"target_recall_{target_recall:g}",
        "fn_constraint_met": (tp / positive >= target_recall) if positive else False,
    }


def copy_directory_contents(source, destination):
    """Merge a directory tree without requiring Python 3.8's dirs_exist_ok."""
    destination.mkdir(parents=True, exist_ok=True)
    for source_path in source.rglob("*"):
        target_path = destination / source_path.relative_to(source)
        if source_path.is_dir():
            target_path.mkdir(parents=True, exist_ok=True)
        else:
            target_path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(source_path), str(target_path))


def cohort_label(hospital):
    """Return the stable folder/report label for a hospital scope."""
    # Pooled runs store all participating hospitals as a list.  The list is
    # configuration detail, not the cohort name used by downstream exports.
    if isinstance(hospital, (list, tuple)):
        return "cohort"
    return str(hospital or "all").lower()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-dir", type=Path, required=True)
    parser.add_argument("--report-dir", type=Path)
    args = parser.parse_args()
    training_dir = args.training_dir.resolve()
    report_dir = (args.report_dir or training_dir.parent / "02-results").resolve()
    records = []
    calibration_rows = []
    for run_dir in sorted(p for p in training_dir.iterdir() if p.is_dir()):
        summary_path = run_dir / "summary.json"
        # Training writes metrics.json at the run root.  Keep the plots path
        # as a fallback for older runs that may have stored it there.
        metrics_path = run_dir / "metrics.json"
        if not metrics_path.is_file():
            metrics_path = run_dir / "plots" / "metrics.json"
        if not (run_dir / "COMPLETE.json").is_file() or not summary_path.is_file() or not metrics_path.is_file():
            continue
        summary, metric_doc = read_json(summary_path), read_json(metrics_path)
        target_type = summary.get("target_type", "")
        metric = "average_precision" if target_type == "binary" else "mae"
        # Current training metrics are partitioned by source (training/test),
        # while older reports stored the selected metrics under `metrics`.
        # Ranking must use the out-of-fold training partition when available.
        metrics = metric_doc.get("metrics")
        if not isinstance(metrics, dict):
            metrics = metric_doc.get("training", {}).get("metrics", {})
        value = metrics.get(metric)
        if value is None or not math.isfinite(float(value)):
            continue
        oof_path = run_dir / "predictions" / "nested_oof_predictions.csv"
        oof_source = "nested_oof"
        if not oof_path.is_file():
            oof_path = run_dir / "predictions" / "oof_predictions.csv"
            oof_source = "grouped_oof"
        calibration, bins = binary_calibration(oof_path) if target_type == "binary" else ({}, [])
        operating = (nested_oof_operating_point(oof_path) if target_type == "binary" else {})
        if target_type == "binary" and operating["fn"] == "":
            continue
        row = {
            "cohort": cohort_label(summary.get("hospital", "all")),
            "target": summary.get("target", ""), "target_type": target_type,
            "metric": metric, "score": float(value), "run": run_dir.name,
            "run_dir": str(run_dir), "algorithm": summary.get("algorithm", ""),
            "evaluation_scope": metric_doc.get(
                "evaluation_scope", summary.get("evaluation_scope", "")
            ),
            "f1": metrics.get("f1", "") if target_type == "binary" else "",
            "roc_auc": metrics.get("roc_auc", "") if target_type == "binary" else "",
            "prevalence": calibration.get("prevalence", ""),
            "mean_predicted_probability": calibration.get("mean_predicted_probability", ""),
            "observed_mortality": calibration.get("observed_mortality", ""),
            "brier_score": calibration.get("brier_score", ""),
            "oof_source": oof_source,
        }
        row.update(operating)
        records.append(row)
        for bin_row in bins:
            calibration_rows.append({
                "target": row["target"], "cohort": row["cohort"], "run": row["run"],
                "evaluation_scope": metric_doc.get("evaluation_scope", ""), **bin_row,
            })
    # Binary runs are compared using nested-OOF discrimination first. AP is
    # treated as tied at the precision shown in the reports, then ROC-AUC,
    # F1, and Brier score resolve the tie. FN/FP rates are final tie-breakers
    # from the target-recall operating point, not the primary objective.
    # Continuous targets retain the MAE ranking.
    def sort_key(row):
        if row["metric"] == "average_precision":
            return (row["target"], row["cohort"],
                    -round(float(row["average_precision_oof"]), 3),
                    -float(row["roc_auc_oof"]), -float(row["f1"]),
                    float(row["brier_score_oof"]), row["fn_rate"],
                    row["fp_rate"], row["run"])
        return (row["target"], row["cohort"], row["score"], row["run"])

    records.sort(key=sort_key)
    counts = {}
    for row in records:
        key = (row["target"], row["cohort"])
        counts[key] = counts.get(key, 0) + 1
        row["rank"] = counts[key]
        row["is_best"] = row["rank"] == 1
    report_dir.mkdir(parents=True, exist_ok=True)
    fields = ["target", "cohort", "rank", "is_best", "target_type", "metric", "score",
              "f1", "roc_auc", "prevalence", "mean_predicted_probability",
              "observed_mortality", "brier_score", "oof_source", "operating_point",
              "fn", "fp", "tn", "tp", "positive_support", "negative_support",
              "fn_rate", "fp_rate", "sensitivity", "threshold_median",
              "fn_constraint_met",
              "average_precision_oof", "roc_auc_oof", "brier_score_oof",
              "algorithm", "run", "run_dir", "evaluation_scope"]
    for filename, rows in (("ranked_models.csv", records), ("best_models.csv", [r for r in records if r["is_best"]])):
        with (report_dir / filename).open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    calibration_fields = ["target", "cohort", "run", "evaluation_scope", "bin", "n",
                          "mean_predicted_probability", "observed_mortality",
                          "observed_mortality_ci_lower", "observed_mortality_ci_upper"]
    with (report_dir / "calibration_bins.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=calibration_fields)
        writer.writeheader()
        writer.writerows(calibration_rows)
    (report_dir / "report.json").write_text(json.dumps({
        "ranking_basis": {
            "binary": [
                "maximize nested OOF average precision (ties at 3 decimals)",
                "maximize nested OOF ROC-AUC",
                "maximize F1",
                "minimize nested OOF Brier score",
                "minimize FN/FP rate as final tie-breakers",
            ],
            "continuous": "minimize mae",
        },
        "binary_operating_point": {
            "target_recall_operating_point": 0.8,
            "hard_sensitivity_constraint": None,
            "primary_source": "nested_oof_predictions.csv",
            "fallback_source": "oof_predictions.csv when nested OOF is unavailable; marked in oof_source",
        },
        "evaluation_scope": "nested grouped OOF when available; grouped OOF fallback when nested predictions are absent",
        "calibration": {
            "source": "nested out-of-fold predictions when available, otherwise grouped out-of-fold predictions",
            "bins": "up to 10 equal-count bins",
            "summary_columns": ["mean_predicted_probability", "observed_mortality", "brier_score"],
            "bin_file": "calibration_bins.csv",
        },
        "completed_scored_runs": len(records),
        "target_cohort_groups": len(counts),
        "ranked_models": "ranked_models.csv", "best_models": "best_models.csv",
    }, indent=2) + "\n", encoding="utf-8")
    best_dir = report_dir / "best_models"
    if best_dir.exists():
        shutil.rmtree(best_dir)
    best_dir.mkdir(parents=True, exist_ok=True)
    for row in (r for r in records if r["is_best"]):
        source = Path(row["run_dir"])
        slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", f"{row['cohort']}__{row['target']}")
        detail = best_dir / slug
        detail.mkdir(parents=True, exist_ok=True)
        for name in ("full_model.joblib", "summary.json", "run_config.json"):
            if (source / name).is_file():
                shutil.copy2(source / name, detail / ("model.joblib" if name == "full_model.joblib" else name))
        prediction_dir = source / "predictions"
        plot_dir = source / "plots"
        downstream_predictions = detail / "predictions"
        shap_dir = prediction_dir / "shap"
        if shap_dir.is_dir():
            copy_directory_contents(shap_dir, downstream_predictions / "shap")
        for name in (
            "insample_predictions.csv", "insample_prediction.csv", "training_predictions.csv",
            "oof_predictions.csv", "nested_oof_predictions.csv",
            "cv_folds.csv",
        ):
            artifact = prediction_dir / name
            if artifact.is_file():
                downstream_predictions.mkdir(parents=True, exist_ok=True)
                shutil.copy2(artifact, downstream_predictions / name)
        trials_path = prediction_dir / "trials.csv"
        if trials_path.is_file():
            shutil.copy2(trials_path, detail / "trials.csv")
        for name in ("optimization_summary.json", "shap_metadata.json", "shap_importance.csv",
                     "shap_features.csv", "shap_matrix.csv", "shap_values.npz",
                     "thresholds.json", "nested_evaluation.json"):
            if (prediction_dir / name).is_file():
                shutil.copy2(prediction_dir / name, detail / name)
        if plot_dir.is_dir():
            copy_directory_contents(plot_dir, detail / "plots")
        metrics_path = plot_dir / "metrics.json"
        if metrics_path.is_file():
            shutil.copy2(metrics_path, detail / "metrics.json")
        history_path = prediction_dir / "rfecv_history.json"
        if history_path.is_file():
            history = read_json(history_path)
            final_data = history.get("full_data") or history.get("full_rfecv", {}).get("state", {})
            steps = final_data.get("history", [])
            if steps:
                step_fields = ["step", "n_features", "metric", "score_delta", "score_change", "fold_scores", "removed_features"]
                with (detail / "rfecv_step_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
                    writer = csv.DictWriter(stream, fieldnames=step_fields)
                    writer.writeheader()
                    previous = None
                    for step in steps:
                        metric_obj = step.get("metric", {})
                        score = step.get("mean_score", metric_obj.get("mean"))
                        delta = step.get("metric_delta_from_previous")
                        if delta is None and previous is not None and score is not None:
                            delta = float(score) - float(previous)
                        writer.writerow({
                            "step": step.get("step"), "n_features": step.get("n_features"),
                            "metric": score, "score_delta": delta,
                            "score_change": "baseline" if delta is None else ("increase" if float(delta) > 0 else "decrease" if float(delta) < 0 else "no_change"),
                            "fold_scores": json.dumps(step.get("fold_scores", metric_obj.get("folds", []))),
                            "removed_features": json.dumps(step.get("removed_features", [])),
                        })
                        previous = score
                # Features surviving to the final RFECV subset receive rank 1;
                # batches removed earlier receive progressively worse ranks.
                elimination = {}
                for step in steps[1:]:
                    for feature in step.get("removed_features", []):
                        elimination[feature] = step.get("step", 0)
                selected = set(final_data.get("selected_features", []))
                all_features = steps[0].get("columns", [])
                final_step = max((int(s.get("step", 0)) for s in steps), default=0)
                with (detail / "rfecv_feature_ranking.csv").open("w", newline="", encoding="utf-8") as stream:
                    fields_rank = ["feature", "rank", "selected", "removed_at_step"]
                    writer = csv.DictWriter(stream, fieldnames=fields_rank)
                    writer.writeheader()
                    feature_rows = []
                    for feature in all_features:
                        selected_flag = feature in selected
                        removed_at = elimination.get(feature)
                        rank = 1 if selected_flag or removed_at is None else final_step - int(removed_at) + 2
                        feature_rows.append({"feature": feature, "rank": rank, "selected": selected_flag, "removed_at_step": removed_at})
                    writer.writerows(sorted(feature_rows, key=lambda x: (x["rank"], x["feature"])))
            shutil.copy2(history_path, detail / "rfecv_history.json")
        (detail / "selection.json").write_text(json.dumps(row, indent=2) + "\n", encoding="utf-8")
    (report_dir / "README.md").write_text(
        "# Training results\n\n"
        "`ranked_models.csv` contains all completed scored runs, ranked within each target and cohort. "
        "`best_models.csv` contains the top ranked run for each group. Binary targets use nested OOF "
        "target-recall predictions for measurement only and rank by FN rate, FP rate, average precision, "
        "ROC-AUC, and Brier score; "
        "when nested OOF predictions are unavailable, grouped OOF is used and marked in `oof_source`. "
        "continuous targets rank by minimum MAE.\n\n"
        "Each folder in `best_models/` contains the selected fitted model, run parameters and metrics, SHAP "
        "importance/artifacts when available, a copy of the complete `plots/` folder generated by "
        "`_02_plot_results.sh`, and RFECV history plus per-step score changes and feature ranking. "
        "For binary targets, `calibration_bins.csv` reports mean predicted mortality and observed mortality "
        "in up to ten equal-count out-of-fold risk bins; `ranked_models.csv` and `best_models.csv` also include "
        "overall mean predicted probability, observed mortality, and Brier score. Calibration is evaluated "
        "on nested out-of-fold predictions when available. RFECV scores are cross-validation selection scores, "
        "not an independent performance estimate.\n",
        encoding="utf-8",
    )
    print(f"Wrote {len(records)} ranked runs across {len(counts)} target/cohort groups to {report_dir}")


if __name__ == "__main__":
    main()

