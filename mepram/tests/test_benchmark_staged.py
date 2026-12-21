"""Staged benchmark generation and fresh training on shared patient holdouts."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
BASE = Path(__file__).resolve().parents[1] / 'modelling'
spec = importlib.util.spec_from_file_location('generate_runs', BASE / 'config/generate_model_runs.py')
generator = importlib.util.module_from_spec(spec)
spec.loader.exec_module(generator)


def test_cartesian_jobs_preserve_direct_and_legacy(tmp_path):
    cfg = json.loads((BASE / 'config/model_runs.json').read_text())
    manifest = yaml.safe_load((BASE / 'config/benchmark_model_runs.yml').read_text())
    jobs = generator.benchmark_training_jobs(manifest['runs'], cfg)
    direct = [j for j in jobs if j['mode'] == 'direct']
    staged = [j for j in jobs if j['mode'] == 'staged']
    assert len(direct) == len(manifest['runs'])
    # Each 3x3 gate/endpoint Cartesian product is emitted twice: once at the
    # selected operating point and once with the endpoint positive-recall
    # target of 0.80.
    assert len(staged) == 18 * len(cfg['benchmark_staged_pairs'])
    for pair in cfg['benchmark_staged_pairs']:
        matches = [j for j in staged if j['gate']['target'] == pair['gate_target']
                   and j['selected']['target'] == pair['target']]
        assert {(j['gate']['selection_rank'], j['selected']['selection_rank']) for j in matches} == {
            (a, b) for a in range(1, 4) for b in range(1, 4)}
    # Render only in pytest's temporary directory; never write real workspace jobs.
    launch = tmp_path / 'launch.sh'
    legacy = [{'name': r['name'], 'sbatch': 'legacy.sbatch', 'output': 'legacy'}
              for scope in cfg['scopes'].values() for r in scope['runs'] if r.get('enabled', True)]
    launch.write_text(generator.launcher([
        {'name': j['name'], 'sbatch': j['name'] + '.sbatch', 'output': j['name']} for j in jobs] + legacy))
    result = subprocess.run(['bash', str(launch), '--list'], capture_output=True, text=True, check=True)
    assert set(result.stdout.splitlines()) == {j['name'] for j in jobs + legacy}


    source = tmp_path / 'benchmark.yml'
    data = tmp_path / 'data.csv'
    data.write_text('sample_weight\n1\n')
    source.write_text(yaml.safe_dump({'data': {'path': str(data)}}))
    manifest['benchmark_config'] = str(source)
    manifest['benchmark_config_sha256'] = hashlib.sha256(source.read_bytes()).hexdigest()
    manifest_file = tmp_path / 'manifest.yml'
    manifest_file.write_text(yaml.safe_dump(manifest))
    cfg['paths']['bind_path'] = str(tmp_path)
    args = argparse.Namespace(benchmark_runs=manifest_file, scope='all', input_data=None,
                              validate_only=False, overwrite_generated=False)
    rendered = generator.generate_benchmark(args, cfg, tmp_path, tmp_path, Path('/mnt'))
    for scope, scope_jobs in rendered.items():
        folder = tmp_path / cfg['scopes'][scope]['directory']
        records = json.loads((folder / 'benchmark_generated_runs.json').read_text())['runs']
        assert len(scope_jobs) == len(records)
        storages = []
        for record in records:
            command = record['command']
            storages.append(command[command.index('--optuna-storage') + 1])
            if record['mode'] == 'staged':
                assert command[command.index('--benchmark-gate-stage') + 1] == record['gate_stage']
                assert command[command.index('--benchmark-stage') + 1] == record['stage']
            subprocess.run(['bash', '-n', str(folder / record['sbatch'])], check=True)
        assert len(storages) == len(set(storages))


@pytest.mark.parametrize('cohort,multiclass', [('oof_gate_positive', False),
                                             ('true_gate_positive', False),
                                             ('oof_gate_positive', True),
                                             ('true_gate_positive', True)])
def test_staged_training_routes_without_holdout_leakage(tmp_path, cohort, multiclass):
    from mepram.modelling.cli import build_arg_parser
    from mepram.modelling.modelling import train_benchmark_staged

    manifest_source = yaml.safe_load((BASE / 'config/benchmark_model_runs.yml').read_text())
    config = yaml.safe_load(Path(manifest_source['benchmark_config']).read_text())
    rng = np.random.default_rng(17)
    size = 300
    frame = pd.DataFrame({'person_id': range(size), 'foco': ['pulmonar'] * size,
                          'edad': rng.normal(60, 10, size), 'pcr': rng.uniform(1, 100, size),
                          'sample_weight': np.ones(size), 'gate': np.tile([0, 1], size // 2),
                          'endpoint': np.tile([0, 1, 2] if multiclass else [0, 0, 1, 1],
                                              size // (3 if multiclass else 4))})
    if multiclass and cohort == 'true_gate_positive':
        frame['endpoint'] = np.where(frame.gate.eq(0), 0, np.tile([1, 1, 2, 2], size // 4))
    data = tmp_path / 'data.csv'
    frame.to_csv(data, index=False)
    config['data']['path'] = str(data)
    config['data']['target_like_columns'] += ['gate', 'endpoint']
    config['targets'] = [{'name': 'gate', 'type': 'binary'},
                         {'name': 'endpoint', 'type': 'multiclass' if multiclass else 'binary'}]
    config['split']['shared_across_jobs'] = True
    config_file = tmp_path / 'benchmark.yml'
    config_file.write_text(yaml.safe_dump(config))
    runs = {target: {'target': target, 'task_type': 'multiclass' if multiclass and target == 'endpoint' else 'binary',
                     'model': 'logistic', 'feature_policy': 'logistic_default',
                     'feature_view': 'raw_vitals', 'feature_set': 'all_features',
                     'missing_data_policy': 'median_drop50',
                     'job_slug': f'{target}__logistic__raw_vitals__all_features__median_drop50'}
            for target in ['gate', 'endpoint']}
    manifest = tmp_path / 'runs.yml'
    manifest.write_text(yaml.safe_dump({'version': 1, 'training_mode': 'benchmark_modelling',
        'benchmark_config': str(config_file),
        'benchmark_config_sha256': hashlib.sha256(config_file.read_bytes()).hexdigest(), 'runs': runs}))
    output = tmp_path / 'training'
    args = build_arg_parser().parse_args(['-db', str(data), '-o', str(output),
        '--benchmark-runs', str(manifest), '--benchmark-training', '--benchmark-stage', 'endpoint',
        '--benchmark-gate-stage', 'gate', '--benchmark-gate-negative-label', '0',
        '--benchmark-stage2-cohort', cohort, '--cv-splits', '2', '--skip-optuna', '--skip-shap-values'])
    train_benchmark_staged(args)
    gate_oof = pd.read_csv(output / 'stage1/target_gate/oof_predictions.csv', index_col='row_index')
    endpoint_oof = pd.read_csv(output / 'stage2/target_endpoint/oof_predictions.csv', index_col='row_index')
    summary = json.loads((output / 'aggregate_summary.json').read_text())
    keep = gate_oof['true'].eq(1) if cohort == 'true_gate_positive' else gate_oof.proba.ge(summary['stage1']['threshold'])
    assert set(endpoint_oof.index) == set(gate_oof.index[keep])
    cascade = pd.read_csv(output / 'cascade_predictions.csv', index_col='row_index')
    assert set(cascade.index).isdisjoint(gate_oof.index)
    assert set(cascade.index) | set(gate_oof.index) == set(range(size))
    assert cascade.loc[~cascade.gate_positive, 'predicted'].eq(0).all()
    assert summary['stage2']['test_rows'] == cascade.gate_positive.sum()
    assert summary['cascade']['test_rows'] == len(cascade)
    assert np.isfinite(summary['cascade']['metrics']['log_loss'])
