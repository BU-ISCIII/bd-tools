"""Smoke test for parallel report generation and shortlist-sized test plots."""

import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_benchmark.reporting import _comparison_table, build_aggregate_report


def test_parallel_report_with_partial_test_evaluation(tmp_path: Path) -> None:
    output_dir = tmp_path / "01-toy_output"
    predictions = pd.DataFrame(
        {
            "fold": [0, 0, 1, 1],
            "row_index": [0, 1, 2, 3],
            "y_true": [0, 0, 1, 1],
            "y_pred": [0, 0, 1, 1],
            "proba_0": [0.9, 0.8, 0.2, 0.1],
            "proba_1": [0.1, 0.2, 0.8, 0.9],
        }
    )
    for name, score, tested in [
        ("model_a", 0.85, True),
        ("model_b", 0.80, False),
    ]:
        job_dir = output_dir / "jobs" / f"toy__{name}__all_views__all_features"
        job_dir.mkdir(parents=True)
        summary = {
            "status": "completed",
            "target": {
                "name": "toy", "task_type": "binary", "main_metric": "roc_auc",
                "positive_label": 1,
            },
            "main_metric": "roc_auc",
            "model": name,
            "feature_policy": {"name": "default"},
            "feature_view": {"name": "all_views"},
            "feature_set": {"name": "all_features"},
            "missing_data_policy": None,
            "validation_uncertainty": {"mean": score, "standard_error": 0.02},
            "metrics": {"validation_cv": {"roc_auc": score}},
        }
        if tested:
            summary["metrics"]["test"] = {"roc_auc": 0.82}
            predictions.to_csv(job_dir / "test_predictions.csv", index=False)
        (job_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
        predictions.to_csv(job_dir / "validation_predictions.csv", index=False)

    report = build_aggregate_report(output_dir, workers=2)
    reports_dir = output_dir / "reports"
    assert report["n_jobs"] == 2
    assert (reports_dir / "report_manifest.json").is_file()
    assert (reports_dir / "toy" / "job_comparison.csv").is_file()
    assert (reports_dir / "toy" / "validation_vs_test__toy.png").is_file()
    assert (reports_dir / "toy" / "validation_test_metric_bars__toy.png").is_file()
    assert len(list((output_dir / "jobs").glob("*/reports/validation_confusion_matrix.png"))) == 2
    rankings = pd.read_csv(reports_dir / "candidate_selection.csv")
    assert rankings["selection_metric"].eq("average_precision").all()
    assert rankings["selection_score"].eq(1.0).all()
    recommended = json.loads((reports_dir / "recommended_candidates.json").read_text())
    assert recommended[0]["selection_metric"] == "average_precision"
    assert recommended[0]["selection_score"] == 1.0


def test_legacy_multiclass_ap_is_recovered_from_oof_predictions(tmp_path: Path) -> None:
    job_dir = tmp_path / "multi"
    job_dir.mkdir()
    pd.DataFrame({
        "fold": [0, 0, 0, 1, 1, 1],
        "y_true": ["a", "b", "c", "a", "b", "c"],
        "proba_a": [0.9, 0.05, 0.05, 0.9, 0.05, 0.05],
        "proba_b": [0.05, 0.9, 0.05, 0.05, 0.9, 0.05],
        "proba_c": [0.05, 0.05, 0.9, 0.05, 0.05, 0.9],
    }).to_csv(job_dir / "validation_predictions.csv", index=False)
    summary = {
        "target": {"name": "multi", "task_type": "multiclass", "main_metric": "log_loss"},
        "model": "catboost", "feature_policy": {"name": "default"},
        "feature_view": {"name": "all_views"},
        "feature_set": {"name": "all_features"},
        "missing_data_policy": None,
        "metrics": {"validation_cv": {"log_loss": 0.2}},
    }
    comparison = _comparison_table([{"summary": summary, "job_dir": job_dir}])
    assert comparison.loc[0, "selection_metric"] == "average_precision_ovr_macro"
    assert comparison.loc[0, "selection_score"] == 1.0
    assert comparison.loc[0, "selection_standard_error"] == 0.0


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as directory:
        test_parallel_report_with_partial_test_evaluation(Path(directory))
    print("parallel report smoke test passed")
