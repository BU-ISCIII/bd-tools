"""Full-workflow regression tests using small synthetic data and real pipelines."""
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from mepram.modelling.export_benchmark_models import export_manifest


FIXTURE_TARGETS = {
    "sepsis": ("sepsis", "catboost"),
    "etiology": ("infected_yes_no", "random_forest"),
    "resistance": ("resistente_cefalosporina", "catboost_calibrated"),
}


def test_export_top_three_configurations(tmp_path):
    config = tmp_path / "config.yml"
    config.write_text("data: {}\n")
    config_hash = hashlib.sha256(config.read_bytes()).hexdigest()
    rows = []
    choices = [(target, model, 0.5 - rank * .01) for target, model in FIXTURE_TARGETS.values()
               if target != "sepsis" for rank in range(3)]
    choices += [("sepsis", "catboost", .9), ("sepsis", "catboost", .895),
                ("sepsis", "catboost_calibrated", .89),
                ("sepsis", "random_forest", .8), ("sepsis", "lightgbm", .7),
                ("sepsis", "xgboost", .6)]
    for rank, (target, model, score) in enumerate(choices, 1):
        view = f"view{rank}"
        slug = f"{target}__{model}__{view}__all_features"
        rows.append(dict(target=target, model=model, feature_policy="default",
                         feature_view=view, feature_set="all_features",
                         missing_data_policy="", job_slug=slug, selection_rank=rank,
                         test_status="test_complete", config_sha256=config_hash,
                         validation_average_precision=score, test_average_precision=1-score))
        summary = tmp_path / "jobs" / slug / "summary.json"
        summary.parent.mkdir(parents=True)
        summary.write_text(json.dumps({"status": "completed", "tuning": {"best_params": {"depth": 4}}}))
    reports = tmp_path / "reports"
    reports.mkdir()
    results = reports / "selected_models_test_results.csv"
    with results.open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    result = export_manifest(results_path=results, benchmark_config=config, output_path=tmp_path / "runs.yml")
    selected = [v for v in result["runs"].values() if v["target"] == "sepsis"]
    assert [v["model"] for v in selected] == ["catboost", "catboost", "catboost_calibrated"]
    assert len({v["job_slug"] for v in selected}) == 3
    assert [v["validation_average_precision"] for v in selected] == [.9, .895, .89]
    assert all(v["model_params"] == {"depth": 4} for v in selected)


@pytest.mark.parametrize("stage", ["sepsis", "sepsis_top2", "sepsis_top3"])
def test_full_modelling_produces_reports_predictions_shap_and_split(tmp_path, stage, monkeypatch):
    from dataclasses import replace
    from mepram.modelling.cli import build_arg_parser
    from mepram.modelling.modelling import run_training, _make_target_aware_train_test_indices
    from mepram.modelling import modelling as workflow

    rng = np.random.default_rng(42)
    size = 100
    df = pd.DataFrame({
        "person_id": np.arange(size), "foco": ["pulmonar"] * size,
        "edad": rng.normal(65, 15, size), "pcr": rng.uniform(1, 100, size),
        "sepsis": [0, 1] * (size // 2), "sample_weight": np.ones(size),
        "resultado_hemo_gnb_selected": ["NEGATIVE", "GNB"] * (size // 2),
        "infected_yes_no": [0, 1] * (size // 2),
        "resistente_cefalosporina": [0, 1] * (size // 2),
    })
    df.loc[0, "pcr"] = np.nan
    data = tmp_path / "data.csv"
    df.to_csv(data, index=False)
    source = Path(__file__).resolve().parents[1] / "modelling/config/benchmark_model_runs.yml"
    manifest = yaml.safe_load(source.read_text())
    config = yaml.safe_load(Path(manifest["benchmark_config"]).read_text())
    config["data"]["path"] = str(data)
    config_path = tmp_path / "benchmark.yml"
    config_path.write_text(yaml.safe_dump(config))
    manifest["benchmark_config"] = str(config_path)
    manifest["benchmark_config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    run = manifest["runs"][stage]
    run["model_params"] = {"iterations": 5} if run["model"].startswith("catboost") else {"n_estimators": 5}
    manifest_path = tmp_path / "runs.yml"
    manifest_path.write_text(yaml.safe_dump(manifest))
    output = tmp_path / "training"
    args = build_arg_parser().parse_args([
        "-db", str(data), "-o", str(output), "--benchmark-runs", str(manifest_path),
        "--benchmark-stage", stage, "--benchmark-training", "--skip-level2", "--skip-level3",
        "--cv-splits", "2", "--binary-trials", "1",
    ])
    # Exercise real Optuna and fresh estimators, with a tiny search space.
    registry = workflow.get_model_registry()
    param = "iterations" if run["model"].startswith("catboost") else "n_estimators"
    registry[run["model"]] = replace(registry[run["model"]], suggest_params=lambda trial, task: {
        param: trial.suggest_int(param, 5, 5)})
    monkeypatch.setattr(workflow, "get_model_registry", lambda: registry)
    run_training(args)
    level = output / "level1_sepsis"
    for filename in ("summary.json", "report_sepsis.txt", "predictions.csv", "optuna_trials.csv",
                     "pipeline.joblib", "oof_predictions.csv", "benchmark_provenance.json",
                     "shap/level1_sepsis_shap_values.npz"):
        assert (level / filename).is_file(), filename
    summary = json.loads((level / "summary.json").read_text())
    assert np.isfinite(summary["pr_auc"])
    import joblib
    trained = joblib.load(level / "pipeline.joblib")
    assert trained.named_steps["feature_selection"].strategy == "shap_rfecv"
    assert not pd.read_csv(level / "rfecv_history.csv").empty

    assert json.loads((output / "aggregate_summary.json").read_text())["level2_etiology"]["skipped"]
    targets = {name: df[name] for name in (args.sepsis_target, args.etiology_target,
               args.etiology_gate_target, args.resistance_gate_target, args.cef_target)}
    train, test = _make_target_aware_train_test_indices(targets, test_size=args.test_size, random_state=args.random_state)
    predictions = pd.read_csv(level / "predictions.csv")
    assert set(predictions.row_index) == set(test)
    oof = pd.read_csv(level / "oof_predictions.csv")
    assert set(oof.row_index) == set(train)
    assert set(oof.row_index).isdisjoint(predictions.row_index)
    assert (output / "processing/patient_split.csv").is_file()


@pytest.mark.parametrize("stage", ["resultado_hemo", "resultado_hemo_gnbselected_binary",
                                   "resultado_inf_gnbselected_binary_top3", "resistente_cefalosporina"])
def test_other_endpoints_train_fresh_binary_and_multiclass(tmp_path, stage, monkeypatch):
    from dataclasses import replace
    from mepram.modelling.cli import build_arg_parser
    from mepram.modelling import modelling as workflow

    size = 120
    rng = np.random.default_rng(4)
    df = pd.DataFrame({
        "person_id": range(size), "foco": ["pulmonar"] * size,
        "edad": rng.normal(60, 10, size), "pcr": rng.uniform(1, 30, size),
        "sample_weight": np.ones(size),
        "resultado_hemo": ["A", "B", "C"] * (size // 3),
        "resultado_hemo_gnb_selected": ["GNBSelected", "OTHER"] * (size // 2),
        "resultado_inf_gnbselected": ["GNBSelected", "OTHER"] * (size // 2),
        "resistente_cefalosporina": [0, 1] * (size // 2),
    })
    data = tmp_path / "data.csv"
    df.to_csv(data, index=False)
    source = Path(__file__).resolve().parents[1] / "modelling/config/benchmark_model_runs.yml"
    manifest = yaml.safe_load(source.read_text())
    config = yaml.safe_load(Path(manifest["benchmark_config"]).read_text())
    config["data"]["path"] = str(data)
    config_path = tmp_path / "benchmark.yml"
    config_path.write_text(yaml.safe_dump(config))
    manifest["benchmark_config"] = str(config_path)
    manifest["benchmark_config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    run = manifest["runs"][stage]
    param = ("iterations" if run["model"].startswith("catboost") else
             "C" if run["model"] == "logistic" else "n_estimators")
    run["model_params"] = {param: 5}
    manifest_path = tmp_path / "runs.yml"
    manifest_path.write_text(yaml.safe_dump(manifest))
    output = tmp_path / "training"
    args = build_arg_parser().parse_args([
        "-db", str(data), "-o", str(output), "--benchmark-runs", str(manifest_path),
        "--benchmark-stage", stage, "--benchmark-training", "--cv-splits", "2",
        "--binary-trials", "1",
    ])
    registry = workflow.get_model_registry()
    registry[run["model"]] = replace(registry[run["model"]], suggest_params=lambda trial, task: {
        param: trial.suggest_int(param, 5, 5)})
    monkeypatch.setattr(workflow, "get_model_registry", lambda: registry)
    workflow.train_benchmark_endpoint(args)
    level = output / f"target_{run['target']}"
    for filename in ("pipeline.joblib", "summary.json", "predictions.csv", "oof_predictions.csv",
                     "optuna_trials.csv", "benchmark_provenance.json",
                     f"shap/{run['target']}_shap_values.npz"):
        assert (level / filename).is_file(), filename
    summary = json.loads((level / "summary.json").read_text())
    assert np.isfinite(summary["metrics"]["log_loss"])
    import joblib
    trained = joblib.load(level / "pipeline.joblib")
    assert trained.named_steps["feature_selection"].strategy == "shap_rfecv"
    assert not pd.read_csv(level / "rfecv_history.csv").empty

    train = pd.read_csv(level / "oof_predictions.csv")
    test = pd.read_csv(level / "predictions.csv")
    assert set(train.row_index).isdisjoint(test.row_index)
    assert len(train) + len(test) == size
    if "gnbselected" in stage:
        assert summary["classes"][1] == "GNBSelected"
