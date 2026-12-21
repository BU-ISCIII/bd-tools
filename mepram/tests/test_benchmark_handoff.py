"""Validation-only selection and the non-submitting benchmark/training handoff."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mepram.modelling.export_benchmark_models import export_manifest


def test_exports_three_per_target_without_any_test_results(tmp_path):
    config = tmp_path / "benchmark.yml"
    config.write_text(yaml.safe_dump({"targets": [{"name": "sepsis"}, {"name": "multiclass"}]}))
    digest = hashlib.sha256(config.read_bytes()).hexdigest()
    report = tmp_path / "reports" / "selected_models.csv"
    report.parent.mkdir()
    rows = []
    for target, task in [("sepsis", "binary"), ("multiclass", "multiclass")]:
        for i in range(4):
            slug = f"{target}__catboost__view{i}__all_features"
            summary = tmp_path / "jobs" / slug / "summary.json"
            summary.parent.mkdir(parents=True)
            summary.write_text(json.dumps({"status": "completed", "tuning": {"best_params": {"depth": i + 3}}}))
            rows.append({"target": target, "task_type": task, "job_slug": slug,
                         "model": "catboost", "feature_view": f"view{i}",
                         "feature_policy": "catboost_default", "feature_set": "all_features",
                         "missing_data_policy": "median_drop40", "config_sha256": digest,
                         "validation_average_precision": 0.9 - i * .1 if task == "binary" else "",
                         "validation_average_precision_ovr_macro": 0.7 - i * .1 if task == "multiclass" else ""})
    with report.open("w") as fh:
        writer = csv.DictWriter(fh, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(reversed(rows))
    result = export_manifest(results_path=report, benchmark_config=config, output_path=tmp_path / "runs.yml")
    assert len(result["runs"]) == 6
    for target in ["sepsis", "multiclass"]:
        selected = [r for r in result["runs"].values() if r["target"] == target]
        assert [r["feature_view"] for r in selected] == ["view0", "view1", "view2"]
        assert [r["model_params"]["depth"] for r in selected] == [3, 4, 5]
        assert all(r["training_overrides"]["feature_selection"] == "shap_rfecv" for r in selected)
        assert all(not any(key.startswith("test_") for key in r) for r in selected)


def test_submit_schedules_reporting_but_never_training(tmp_path):
    workspace = Path(__file__).resolve().parents[4]
    source = workspace / "ANALYSIS/02-ML_BENCHMARK/_03_submit.sh"
    (tmp_path / "_03_submit.sh").write_text(source.read_text())
    for filename in ["ml_benchmark_0-99.sbatch", "ml_benchmark_100-199.sbatch",
                     "ml_benchmark_selected_test_previous.sbatch"]:
        (tmp_path / filename).touch()
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    stub = bin_dir / "sbatch"
    stub.write_text('#!/bin/bash\nprintf "%s\\n" "$*" >> "$SUBMISSION_LOG"\necho 1234\n')
    stub.chmod(0o755)
    log = tmp_path / "submitted.txt"
    env = dict(os.environ, PATH=f"{bin_dir}:{os.environ['PATH']}", SUBMISSION_LOG=str(log))
    subprocess.run(["bash", str(tmp_path / "_03_submit.sh")], env=env, check=True, capture_output=True)
    submissions = log.read_text().splitlines()
    assert len(submissions) == 3
    assert all("selected_test" not in line and "03-TRAINING" not in line for line in submissions)
    assert "--dependency=afterok:1234:1234" in submissions[-1]
    assert submissions[-1].endswith("_04_run_build_report.sh")
