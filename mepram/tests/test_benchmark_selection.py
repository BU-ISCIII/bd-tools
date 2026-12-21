"""PR selection stays validation-only and emits ROC/PR curves."""

import json
import hashlib
import sys
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ml_benchmark.jobs import build_job_matrix
from ml_benchmark.selection_model import (
    _pr_data, _roc_points, plot_selected_prs, prepare_test_array,
    select_top_models, summarize_test_results,
)
from ml_benchmark.types import FeaturePolicySpec, FeatureSetSpec, FeatureViewSpec, TargetSpec


def test_select_top_models_uses_average_precision_and_ignores_test() -> None:
    rows = []
    for target, metric, scores in [
        ("binary", "roc_auc", [0.70, 0.90, 0.80]),
        ("loss", "log_loss", [0.30, 0.10, 0.20]),
    ]:
        for index, score in enumerate(scores):
            rows.append(
                {
                    "job_slug": f"{target}_{index}",
                    "target": target,
                    "task_type": "binary",
                    "main_metric": metric,
                    "model": "example",
                    "feature_policy": "default",
                    "feature_view": "all_views",
                    "feature_set": "all_features",
                    "missing_data_policy": "median",
                    "selection_score": score,
                    "validation_roc_auc": score,
                    "validation_average_precision": [0.60, 0.40, 0.80][index],
                    "test_roc_auc": 1 - score,
                    "test_evaluated": True,
                }
            )
    chosen = select_top_models(pd.DataFrame(rows), 2)
    assert chosen.groupby("target").size().to_dict() == {"binary": 2, "loss": 2}
    assert chosen["job_slug"].tolist() == ["binary_2", "binary_0", "loss_2", "loss_0"]
    assert chosen["selection_rank"].tolist() == [1, 2, 1, 2]
    assert chosen["selection_metric"].eq("average_precision").all()
    assert chosen["selection_score"].tolist() == [0.8, 0.6, 0.8, 0.6]
    assert "benchmark_selection_score" in chosen
    assert "validation_roc_auc" in chosen
    assert "test_roc_auc" not in chosen
    assert "test_evaluated" not in chosen


def test_roc_points_binary_and_multiclass(tmp_path: Path) -> None:
    jobs = tmp_path / "jobs"
    for slug, target_type, labels, probabilities in [
        ("binary", "binary", [0, 1, 0, 1], {"proba_0": [0.9, 0.1, 0.8, 0.2], "proba_1": [0.1, 0.9, 0.2, 0.8]}),
        ("multi", "multiclass", ["a", "b", "c"], {"proba_a": [0.8, 0.1, 0.1], "proba_b": [0.1, 0.8, 0.1], "proba_c": [0.1, 0.1, 0.8]}),
    ]:
        job_dir = jobs / slug
        job_dir.mkdir(parents=True)
        (job_dir / "summary.json").write_text(
            json.dumps({"status": "completed", "target": {"task_type": target_type}}),
            encoding="utf-8",
        )
        pd.DataFrame({"y_true": labels, **probabilities}).to_csv(
            job_dir / "validation_predictions.csv", index=False
        )
        fpr, tpr, area, curve_type = _roc_points(
            pd.Series({"job_slug": slug, "task_type": target_type}), jobs
        )
        assert np.isclose(area, 1.0)
        assert fpr[0] == 0 and tpr[-1] == 1
        assert curve_type
        recall, precision, ap, baseline, curve_type = _pr_data(
            pd.Series({"job_slug": slug, "task_type": target_type}), jobs
        )
        assert np.isclose(ap, 1.0)
        assert 0 < baseline < 1
        assert len(recall) == len(precision)
        assert curve_type

    rankings = pd.DataFrame([{
        "job_slug": "multi", "target": "multi", "task_type": "multiclass",
        "main_metric": "log_loss", "model": "example", "feature_policy": "default",
        "feature_view": "all_views", "feature_set": "all_features",
        "missing_data_policy": "median", "selection_score": 0.1,
    }])
    selected = select_top_models(rankings, 1, jobs)
    assert selected.loc[0, "selection_metric"] == "average_precision_ovr_macro"
    assert np.isclose(selected.loc[0, "selection_score"], 1.0)
    assert plot_selected_prs(selected, tmp_path, split="validation")[0].is_file()


def test_prepare_test_array_freezes_selection_and_requests_test(tmp_path: Path) -> None:
    output_dir = tmp_path / "benchmark_output"
    reports_dir = output_dir / "reports"
    reports_dir.mkdir(parents=True)
    config_path = tmp_path / "benchmark.yml"
    config_path.write_text("test: true\n", encoding="utf-8")
    config = SimpleNamespace(
        path=config_path,
        raw={"output_dir": str(output_dir), "slurm": {}},
        targets=[TargetSpec(name="outcome", task_type="binary", main_metric="roc_auc")],
        models=["logistic"],
        feature_policies={"default": FeaturePolicySpec(name="default")},
        model_feature_policies={},
        feature_views=[FeatureViewSpec(name="all_views")],
        feature_sets=[FeatureSetSpec(name="all_features", strategy="none")],
        missing_data_policies=[],
    )
    job = build_job_matrix(config)[0]
    job_dir = output_dir / "jobs" / job.slug
    job_dir.mkdir(parents=True)
    (job_dir / "summary.json").write_text(
        json.dumps({
            "status": "completed", "target": asdict(job.target),
            "feature_policy": asdict(job.feature_policy),
            "feature_view": asdict(job.feature_view),
            "feature_set": asdict(job.feature_set),
            "missing_data_policy": None,
        }),
        encoding="utf-8",
    )
    selection_csv = reports_dir / "selected_models.csv"
    pd.DataFrame([{
        "job_slug": job.slug,
        "selection_rank": 1,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "target": "outcome",
        "task_type": "binary",
        "main_metric": "roc_auc",
        "selection_score": 0.8,
        "selection_metric": "average_precision",
        "validation_main_metric": 0.8,
        "model": "logistic",
        "feature_policy": "default",
        "feature_view": "all_views",
        "feature_set": "all_features",
        "missing_data_policy": "",
    }]).to_csv(selection_csv, index=False)
    script_path = prepare_test_array(config, selection_csv)
    script = script_path.read_text(encoding="utf-8")
    assert "--evaluate-test" in script
    assert "--array=0-0" in script
    assert "benchmark YAML changed" in script
    assert list(reports_dir.glob("selected_models_test_*.tsv"))
    assert script_path.with_suffix(".csv").read_bytes() == selection_csv.read_bytes()

    summary = json.loads((job_dir / "summary.json").read_text(encoding="utf-8"))
    summary["test_evaluated"] = True
    summary["metrics"] = {
        "validation_cv": {"roc_auc": 0.8},
        "test": {"roc_auc": 0.75, "accuracy": 0.75},
    }
    (job_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    pd.DataFrame({
        "y_true": [0, 0, 1, 1],
        "y_pred": [0, 0, 1, 1],
        "proba_0": [0.9, 0.8, 0.2, 0.1],
        "proba_1": [0.1, 0.2, 0.8, 0.9],
    }).to_csv(job_dir / "test_predictions.csv", index=False)
    results_path, n_tested, plots = summarize_test_results(
        config, script_path.with_suffix(".csv")
    )
    results = pd.read_csv(results_path)
    assert n_tested == 1
    assert results.loc[0, "test_status"] == "test_complete"
    assert results.loc[0, "test_roc_auc"] == 0.75
    assert np.isclose(results.loc[0, "test_minus_validation_main_metric"], -0.05)
    assert np.isclose(results.loc[0, "test_selection_score"], 1.0)
    assert np.isclose(results.loc[0, "test_minus_selection_score"], 0.2)
    assert {plot.name for plot in plots} == {
        "selected_models_test_roc.png", "selected_models_test_pr.png"
    }
    assert all(plot.is_file() for plot in plots)
    assert (job_dir / "reports" / "test_confusion_matrix.png").is_file()
