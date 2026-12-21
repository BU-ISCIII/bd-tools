"""Selection and contract checks for benchmark-equivalent final refits."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mepram.ml_benchmark.config import load_config
from mepram.modelling.modelling import _resolve_job
from mepram.modelling.export_benchmark_models import export_manifest


FIXTURE_TARGETS = {
    "sepsis": ("sepsis", "catboost"),
    "etiology": ("infected_yes_no", "random_forest"),
    "resistance": ("resistente_cefalosporina", "catboost_calibrated"),
}


def test_export_ranks_by_validation_ap_not_test_ap(tmp_path: Path) -> None:
    config = tmp_path / "benchmark.yml"
    config.write_text("data: {}\n", encoding="utf-8")
    config_hash = hashlib.sha256(config.read_bytes()).hexdigest()
    reports = tmp_path / "reports"
    reports.mkdir()
    result_path = reports / "selected_models_test_results.csv"
    fieldnames = [
        "target", "model", "feature_policy", "feature_view", "feature_set",
        "missing_data_policy", "job_slug", "selection_rank", "test_status",
        "config_sha256", "validation_average_precision", "test_average_precision",
    ]
    rows = []
    for stage, (target, model) in FIXTURE_TARGETS.items():
        for rank, (validation_ap, test_ap) in enumerate(((0.6, 0.5), (0.5, 0.9)), 1):
            slug = f"{target}__{model}__view{rank}__all_features__median_drop40"
            rows.append(dict(target=target, model=model, feature_policy="default",
                             feature_view=f"view{rank}", feature_set="all_features",
                             missing_data_policy="median_drop40", job_slug=slug,
                             selection_rank=str(rank), test_status="test_complete",
                             config_sha256=config_hash,
                             validation_average_precision=str(validation_ap),
                             test_average_precision=str(test_ap)))
            summary = tmp_path / "jobs" / slug / "summary.json"
            summary.parent.mkdir(parents=True)
            summary.write_text(json.dumps({"status": "completed", "tuning": {
                "best_params": {}}}), encoding="utf-8")
    with result_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    exported = export_manifest(results_path=result_path, benchmark_config=config,
                               output_path=tmp_path / "runs.yml", top_n=1)
    assert all(run["feature_view"] == "view1" for run in exported["runs"].values())
    assert all("test_average_precision" not in run for run in exported["runs"].values())


def test_exported_jobs_resolve_against_exact_benchmark_config() -> None:
    manifest_path = Path(__file__).resolve().parents[1] / "modelling" / "config" / "benchmark_model_runs.yml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    config = load_config(manifest["benchmark_config"])
    assert hashlib.sha256(Path(manifest["benchmark_config"]).read_bytes()).hexdigest() == manifest["benchmark_config_sha256"]
    for stage, run in manifest["runs"].items():
        job = _resolve_job(config, run)
        assert job.slug == run["job_slug"]
        assert job.feature_policy.iqr_outlier_handling == "train_fit"
        assert job.feature_policy.iqr_multiplier == 5.0
        assert job.missing_data_policy.name in {"knn10_drop50", "native_numeric_missing_drop50"}
        assert job.missing_data_policy.max_feature_missing_fraction == 0.5


def test_job_manifest_rejects_mismatched_slug() -> None:
    manifest_path = Path(__file__).resolve().parents[1] / "modelling" / "config" / "benchmark_model_runs.yml"
    manifest = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    config = load_config(manifest["benchmark_config"])
    bad = dict(manifest["runs"]["sepsis"], job_slug="not-the-selected-job")
    try:
        _resolve_job(config, bad)
    except ValueError as exc:
        assert "slug mismatch" in str(exc)
    else:
        raise AssertionError("A mismatched job slug must be rejected")
