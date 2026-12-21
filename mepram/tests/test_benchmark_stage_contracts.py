"""Actual heterogeneous modelling stages retain independent benchmark contracts."""
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mepram.modelling.cli import build_arg_parser, main
from mepram.modelling import modelling as workflow

BASE = Path(__file__).resolve().parents[1]


@pytest.fixture
def heterogeneous_run(tmp_path):
    config = yaml.safe_load((BASE / 'preprocess/config/ml_benchmark.yml').read_text())
    rng = np.random.default_rng(5)
    size = 180
    data = tmp_path / 'data.csv'
    frame = pd.DataFrame({
        'person_id': range(size), 'foco': ['pulmonar'] * size,
        'sample_weight': np.ones(size), 'gate': np.tile([0, 1], size // 2),
        'endpoint': np.tile([0, 0, 1, 1], size // 4),
        'gate_only_a': rng.normal(size=size), 'gate_only_b': rng.normal(size=size),
        'endpoint_only_a': rng.normal(size=size), 'endpoint_only_b': rng.normal(size=size),
    })
    frame.loc[::7, 'gate_only_a'] = np.nan
    frame.loc[::9, 'endpoint_only_a'] = np.nan
    frame.to_csv(data, index=False)
    config['data']['path'] = str(data)
    config['data']['target_like_columns'] += ['gate', 'endpoint']
    config['targets'] = [{'name': name, 'type': 'binary'} for name in ['gate', 'endpoint']]
    config['feature_views'] = [
        {'name': 'gate_view', 'include_patterns': ['gate_only_*']},
        {'name': 'endpoint_view', 'include_patterns': ['endpoint_only_*']},
    ]
    config['feature_selection']['cache_enabled'] = False
    # Deliberately different source CV: full modelling must apply its CV=3
    # both with and without an explicit feature-selection override.
    config['split']['cv_splits'] = 5
    config['feature_selection']['shap_rfecv']['cv_splits'] = 2
    config['feature_selection']['shap_rfecv']['selector_estimator_params']['random_forest'] = {'n_estimators': 5}
    config_file = tmp_path / 'benchmark.yml'
    config_file.write_text(yaml.safe_dump(config))
    gate = {'target': 'gate', 'task_type': 'binary', 'model': 'random_forest',
            'feature_policy': 'tree_default', 'feature_view': 'gate_view',
            'feature_set': 'all_features', 'missing_data_policy': 'knn10_drop50',
            'model_params': {'n_estimators': 5, 'max_depth': 2},
            'training_overrides': {'feature_selection': 'shap_rfecv', 'min_features_to_select': 1}}
    endpoint = {'target': 'endpoint', 'task_type': 'binary', 'model': 'catboost',
                'feature_policy': 'catboost_default', 'feature_view': 'endpoint_view',
                'feature_set': 'all_features', 'missing_data_policy': 'native_numeric_missing_drop50',
                'model_params': {'iterations': 5, 'depth': 2}}
    for run in [gate, endpoint]:
        run['job_slug'] = '__'.join(run[key] for key in ['target', 'model', 'feature_view', 'feature_set', 'missing_data_policy'])
    manifest = {'version': 1, 'training_mode': 'benchmark_modelling',
                'benchmark_config': str(config_file),
                'benchmark_config_sha256': hashlib.sha256(config_file.read_bytes()).hexdigest(),
                'runs': {'gate_choice': gate, 'endpoint_choice': endpoint}}
    manifest_file = tmp_path / 'manifest.yml'
    manifest_file.write_text(yaml.safe_dump(manifest))
    argv = ['-db', str(data), '-o', str(tmp_path / 'training'),
            '--benchmark-runs', str(manifest_file), '--benchmark-training',
            '--benchmark-stage', 'endpoint_choice', '--benchmark-gate-stage', 'gate_choice',
            '--benchmark-gate-negative-label', '0', '--benchmark-stage2-cohort', 'true_gate_positive',
            '--model-type', 'xgb', '--binary-trials', '1', '--skip-shap-values']
    return argv, manifest_file, manifest


@pytest.mark.parametrize('calibrated', [False, True])
def test_cli_trains_random_forest_then_catboost_with_separate_contracts(heterogeneous_run, monkeypatch, calibrated):
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.calibration import CalibratedClassifierCV
    from mepram.ml_benchmark.models.catboost_model import NativeCatBoostClassifier

    argv, manifest_file, manifest = heterogeneous_run
    if calibrated:
        run = manifest['runs']['endpoint_choice']
        run['model'] = run['feature_policy'] = 'catboost_calibrated'
        run['job_slug'] = run['job_slug'].replace('__catboost__', '__catboost_calibrated__')
        manifest_file.write_text(yaml.safe_dump(manifest))
    registry = workflow.get_model_registry()
    registry['random_forest'] = replace(registry['random_forest'], suggest_params=lambda trial, task: {
        'n_estimators': trial.suggest_int('n_estimators', 5, 5), 'max_depth': trial.suggest_int('max_depth', 2, 2)})
    cat_name = 'catboost_calibrated' if calibrated else 'catboost'
    registry[cat_name] = replace(registry[cat_name], suggest_params=lambda trial, task: {
        'iterations': trial.suggest_int('iterations', 5, 5), 'depth': trial.suggest_int('depth', 2, 2)})
    monkeypatch.setattr(workflow, 'get_model_registry', lambda: registry)
    monkeypatch.setattr(sys, 'argv', ['modelling'] + argv)
    main()
    args = build_arg_parser().parse_args(argv)
    assert args.cv_splits == 3
    output = Path(args.output_dir)
    gate_dir, endpoint_dir = output / 'stage1/target_gate', output / 'stage2/target_endpoint'
    gate = joblib.load(gate_dir / 'pipeline.joblib')
    endpoint = joblib.load(endpoint_dir / 'pipeline.joblib')
    # Final 03-TRAINING artifacts are calibrated even when the selected
    # benchmark candidate itself was uncalibrated. Benchmark ranking remains
    # unchanged; this assertion covers the full-training override.
    assert isinstance(gate['model'], CalibratedClassifierCV)
    assert isinstance(gate['model'].calibrated_classifiers_[0].estimator, RandomForestClassifier)
    assert isinstance(endpoint['model'], CalibratedClassifierCV)
    assert isinstance(endpoint['model'].calibrated_classifiers_[0].estimator, NativeCatBoostClassifier)
    assert gate['feature_selection'].strategy == 'shap_rfecv'
    assert endpoint['feature_selection'].strategy == 'none'
    assert gate['model'].n_estimators == 5
    for folder, model, view, missing, prefix in [
        (gate_dir, 'random_forest', 'gate_view', 'knn10_drop50', 'gate_only_'),
        (endpoint_dir, cat_name, 'endpoint_view', 'native_numeric_missing_drop50', 'endpoint_only_'),
    ]:
        contract = json.loads((folder / 'resolved_contract.json').read_text())
        assert contract['model'] == model
        assert contract['feature_view']['name'] == view
        assert contract['missing_data_policy']['name'] == missing
        assert contract['split']['cv_splits'] == contract['rfecv']['cv_splits'] == contract['effective_cv_splits'] == 3
        assert all(name.startswith(prefix) for name in contract['input_features'])
        assert all(name.startswith(prefix) for name in contract['transformed_features'])
        assert set(pd.read_csv(folder / 'cv_assignments.csv').validation_fold) == {1, 2, 3}
        assert pd.read_csv(folder / 'optuna_trials.csv').state.tolist() == ['COMPLETE']
    assert not pd.read_csv(gate_dir / 'rfecv_history.csv').empty
    provenance = json.loads((endpoint_dir / 'benchmark_provenance.json').read_text())
    assert provenance['training_contract']['feature_policy']['calibration']['enabled'] is True
    summary = json.loads((output / 'aggregate_summary.json').read_text())
    assert summary['stage1']['model'] == 'random_forest'
    assert summary['stage2']['model'] == cat_name


def test_invalid_second_stage_fails_before_training(heterogeneous_run, monkeypatch):
    argv, path, manifest = heterogeneous_run
    manifest['runs']['endpoint_choice']['feature_view'] = 'missing_view'
    path.write_text(yaml.safe_dump(manifest))
    monkeypatch.setattr(workflow, 'fit_benchmark_level1', lambda *a: pytest.fail('Invalid contract must fail before fitting'))
    args = build_arg_parser().parse_args(argv)
    with pytest.raises(ValueError, match='missing_view'):
        workflow.train_benchmark_staged(args)
    assert not Path(args.output_dir).exists()


def test_saved_model_reloads_and_matches_predictions(heterogeneous_run, monkeypatch):
    argv, manifest_file, manifest = heterogeneous_run
    args = build_arg_parser().parse_args(argv + ['--skip-optuna'])
    workflow.train_benchmark_staged(args)
    output = Path(args.output_dir)
    frame = pd.read_csv(args.database_file)
    predictions = pd.read_csv(output / 'cascade_predictions.csv', index_col='row_index')
    model = joblib.load(output / 'cascade_model.joblib')
    X = frame.loc[predictions.index]
    assert model.predict(X).tolist() == predictions.predicted.astype(str).tolist()
    np.testing.assert_allclose(model.predict_proba(X), predictions[['proba_0', 'proba_1']])
    for stage in ['stage1/target_gate', 'stage2/target_endpoint']:
        folder = output / stage
        shortlist = pd.read_csv(folder / 'top20_features.csv')
        assert shortlist.importance.is_monotonic_decreasing
        assert shortlist.source.eq('training_fitted_model').all()
        assert len(shortlist) <= 20
        assert (folder / 'model_metadata.json').exists()
