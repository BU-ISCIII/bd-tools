"""Selection ignores holdout outcomes; exported models preserve predictions."""
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mepram.production.select_model import select
from mepram.production.prepare_candidates import prepare
from mepram.production.collect_results import collect
from mepram.modelling.prediction_models import EndpointModel
from mepram.production.export_model import export


def test_selection_uses_cv_and_checks_cohorts():
    base = dict(target="x", target_contract={"name": "x"}, data_sha256="same", staged=False, patient_split_sha256="same", cv_assignments_sha256="same",
                model_sha256="model", metadata_sha256="meta", contract_sha256="contract")
    rows = [dict(base, stage_dir="a", cv_average_precision=.8, n_model_features=30, holdout_metrics={"ap": .1}),
            dict(base, stage_dir="b", cv_average_precision=.795, n_model_features=10, holdout_metrics={"ap": .99}),
            {"target": "x", "stage_dir": "legacy", "staged": False, "cv_average_precision": None}]
    assert select(rows, "x")["selected"]["stage_dir"] == "a"
    result = select(rows, "x", .01)
    assert result["selected"]["stage_dir"] == "b"
    assert result["candidate_count"] == 2
    rows[1]["cv_assignments_sha256"] = "different"
    with pytest.raises(ValueError, match="different"):
        select(rows, "x")


def test_inventory_export_and_tamper_detection(tmp_path):
    stage = tmp_path / "training/run/target_x"
    stage.mkdir(parents=True)
    (stage.parent / "processing").mkdir()
    (stage.parent / "processing/patient_split.csv").write_text("row_index,split\n0,train\n")
    (stage / "cv_assignments.csv").write_text("row_index,validation_fold\n0,1\n")
    X = pd.DataFrame({"a": [-2., -1., 1., 2.]})
    fitted = LogisticRegression().fit(X, [0, 0, 1, 1])
    model = EndpointModel(fitted, ["a"], ["no", "yes"], ["no", "yes"], .5)
    joblib.dump(model, stage / "model.joblib")
    for name, payload in {
        "summary.json": {"target": "x", "metrics": {"average_precision": .99}},
        "benchmark_provenance.json": {"cv_average_precision": .8, "data_sha256": "same"},
        "resolved_contract.json": {"target": {"name": "x"}, "input_features": ["a"], "transformed_features": ["a"]},
        "model_metadata.json": {"input_kind": "raw_predictor_dataframe", "input_features": ["a"], "classes": ["no", "yes"], "threshold": .5},
    }.items():
        (stage / name).write_text(json.dumps(payload))
    selected = tmp_path / "selected.json"
    selected.write_text(json.dumps(select(collect(tmp_path / "training"), "x")))
    sample = tmp_path / "sample.csv"
    X.to_csv(sample, index=False)
    output = tmp_path / "bundle"
    export(selected, output, sample)
    np.testing.assert_array_equal(joblib.load(output / "model.joblib").predict(X), model.predict(X))
    assert not (output / "sample.csv").exists()
    with pytest.raises(FileExistsError):
        export(selected, output, sample)
    (stage / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="changed"):
        export(selected, tmp_path / "second", sample)


def test_prepare_budgets_preserves_source(tmp_path):
    config = tmp_path / "config.yml"
    config.write_text("data:\n  weight_column: sample_weight\n")
    database = tmp_path / "data.csv"
    database.write_text("x\n1\n")
    manifest = tmp_path / "source.yml"
    manifest.write_text(yaml.safe_dump({"training_mode": "benchmark_modelling", "benchmark_config": "config.yml",
        "benchmark_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "runs": {"sepsis": {"target": "sepsis", "training_overrides": {"feature_selection": "shap_rfecv"}}}}))
    before = manifest.read_bytes()
    result = prepare(manifest, tmp_path / "experiment", database)
    assert [r["training_overrides"]["max_features"] for r in result["runs"].values()] == [10, 20, 30, None]
    assert result["runs"]["sepsis__features_all"]["training_overrides"]["feature_selection"] == "all"
    assert manifest.read_bytes() == before


def test_training_override_replaces_source_feature_cap():
    from dataclasses import replace
    from mepram.modelling.modelling import _apply_training_overrides, _resolve_job
    from mepram.modelling.cli import build_arg_parser
    from mepram.ml_benchmark.config import load_config
    base = Path(__file__).resolve().parents[1]
    manifest = yaml.safe_load((base / "modelling/config/benchmark_model_runs.yml").read_text())
    config = load_config(Path(manifest["benchmark_config"]))
    run = next(iter(manifest["runs"].values()))
    job = _resolve_job(config, run)
    job = replace(job, feature_set=replace(job.feature_set, max_features=5))
    args = build_arg_parser().parse_args([])
    limited = _apply_training_overrides(config, job, {"training_overrides": {"feature_selection": "shap_rfecv", "max_features": 20}}, args)
    assert limited.feature_set.max_features == 20
    full = _apply_training_overrides(config, job, {"training_overrides": {"feature_selection": "all"}}, args)
    assert full.feature_set.strategy == "none" and full.feature_set.max_features is None
