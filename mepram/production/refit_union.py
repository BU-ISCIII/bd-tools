"""Prepare, refit and evaluate the selected four components on a fixed feature union."""
import argparse
import copy
import csv
import json
import shutil
import shlex
from pathlib import Path

import yaml

from .evaluate_targets import read, digest, select_targets, features, evaluation_report
from mepram.schema import SCHEMA_VERSION, canonical_manifest_role

ROLES = ('sepsis', 'gate', 'etiology_subtype', 'resistance_subtype')


def restricted_predictors(columns, inputs, lineage, union):
    """Only retain predictors whose complete original dependency set is allowed."""
    allowed = set(union)
    return [name for name in columns if name in inputs and lineage.get(name)
            and set(lineage[name]).issubset(allowed)]


def cascade_contract(index, area):
    """Return cascade routing metadata for either selection-manifest format."""
    value = index.get('staged_selection', {}).get(area)
    if not value:
        return None
    if isinstance(value, dict):
        return {key: value[key] for key in ('training_cohort', 'negative_label')}
    if isinstance(value, str):
        summary_path = Path(value) / 'aggregate_summary.json'
        if summary_path.is_file():
            summary = read(summary_path)
            return {'training_cohort': summary['stage2_training_cohort'],
                    'negative_label': summary['cascade']['negative_label']}
    raise ValueError(f'Unsupported staged selection metadata for {area}')


def prepare(selections, candidates, feature_map, source_config, database, output,
            budget=20, trials=1000, allow_config_mismatch=False):
    if trials < 1:
        raise ValueError('Optuna trial count must be positive')
    selections, candidates, feature_map, source_config, database, output = [
        Path(p).resolve() for p in (selections, candidates, feature_map, source_config, database, output)]
    if output.exists() and (not output.is_dir() or
                            (any(output.iterdir()) and not (output / 'plan.json').is_file())):
        raise FileExistsError('Incomplete or unrelated experiment; use a new experiment directory: ' + str(output))
    index, candidate_data = read(selections), read(candidates)
    if candidate_data['selections_sha256'] != digest(selections):
        raise ValueError('Candidate features are stale; rerun evaluation step 04')
    entries = {e['role']: e for e in index['targets'] if e['status'] == 'selected'}
    if set(entries) != set(ROLES):
        raise ValueError('Require exactly four selected components')
    ranked = {m['role']: m for m in candidate_data['models']}
    if set(ranked) != set(ROLES) or any(m['status'] != 'ranked' for m in ranked.values()):
        raise ValueError('Require feature rankings for all four components')
    union = sorted({f for m in ranked.values() for f in m['top_features'][str(budget)]})
    if not union or union != sorted(candidate_data['unions'][str(budget)]['union']):
        raise ValueError('Candidate union is empty or inconsistent with component rankings')
    lineage = read(feature_map)['transformed_to_original']
    config = yaml.safe_load(source_config.read_text())
    # Predictor-dependent row removal would change the cohort after restriction.
    if config.get('row_filters', {}).get('feature_na_filter', {}).get('enabled'):
        raise ValueError('Disable predictor-dependent row filtering before a comparable restricted refit')
    runs, contracts, summaries = {}, {}, {}
    for role, entry in entries.items():
        row = entry['result']['selected']; stage = Path(row['stage_dir'])
        for filename, key in [('resolved_contract.json', 'contract_sha256'),
                              ('summary.json', 'summary_sha256'),
                              ('benchmark_provenance.json', 'provenance_sha256')]:
            if digest(stage / filename) != row[key]:
                raise ValueError('Selected artifact changed: ' + str(stage / filename))
        provenance = read(stage / 'benchmark_provenance.json')
        if provenance['benchmark_config_sha256'] != digest(source_config) and not allow_config_mismatch:
            raise ValueError('Source configuration differs from selected training configuration')
        if provenance['data_sha256'] != digest(database):
            raise ValueError('Source data differs from selected training data')
        contract = contracts[role] = read(stage / 'resolved_contract.json')
        summaries[role] = read(stage / 'summary.json')
        run = copy.deepcopy(provenance['selection'])
        run['model_params'] = contract['fitted_model_params']
        run['training_overrides'] = {'feature_selection': 'shap_rfecv', 'max_features': None,
                                     'min_features_to_select': 1, 'original_feature_map': lineage}
        runs[role] = run
    with database.open(newline='') as stream:
        columns = next(csv.reader(stream))
    inputs = {c for contract in contracts.values() for c in contract['input_features']}
    predictors = restricted_predictors(columns, inputs, lineage, union)
    if not predictors:
        raise ValueError('No predictors have complete lineage inside the requested union')
    data = config['data']
    required = {data.get('weight_column'), config['split'].get('group_column')}
    required.update(c for contract in contracts.values()
                    for c in (contract['target'].get('columns') or [contract['target']['name']]))
    required.update(rule['column'] for rule in config.get('row_filters', {}).get('cohort_filters', [])
                    if rule.get('enabled'))
    required.discard(None)
    if required - set(columns):
        raise ValueError('Missing training support columns: ' + str(sorted(required - set(columns))))
    # Keep existing outcome and identifier columns for legacy sepsis training too.
    reserved = set(data.get('target_like_columns', [])) | set(data.get('id_variables', []))
    reserved.update(c for target in config['targets'] for c in (target.get('columns') or [target['name']]))
    reserved.update({data.get('weight_column'), config['split'].get('group_column')})
    support = (required | reserved) & set(columns)
    predictors = [c for c in predictors if c not in reserved]
    if not predictors:
        raise ValueError('No non-outcome predictors remain')
    retained = [c for c in columns if c in set(predictors) | support]
    # Explicit allowlist also prevents cohort-only support columns entering X.
    data['feature_exclude_columns'] = sorted(set(data.get('feature_exclude_columns', [])) |
                                             (support - set(predictors)))
    data['path'] = str(output / 'input.csv')
    config['output_dir'] = str(output / 'runs')
    if (output / 'plan.json').is_file():
        _, existing = checked_plan(output)
        expected = dict(budget_per_component=budget, original_union=union,
                        training={'optuna_trials': trials, 'feature_selection': 'shap_rfecv'},
                        predictors=predictors, support_columns=sorted(support),
                        selections_sha256=digest(selections), candidates_sha256=digest(candidates),
                        feature_map_sha256=digest(feature_map), source_data_sha256=digest(database))
        changed = [key for key, value in expected.items() if existing.get(key) != value]
        if yaml.safe_load((output / 'benchmark_config.yml').read_text()) != config:
            changed.append('source configuration')
        if yaml.safe_load((output / 'selected_runs.yml').read_text())['runs'] != runs:
            changed.append('selected model settings')
        if changed:
            raise ValueError('Existing experiment does not match requested preparation (' +
                             ', '.join(changed) + '); set MEPRAM_EXPERIMENT to a new directory')
        print('Reusing verified preparation: ' + str(output))
        if (output / 'runs').exists():
            print('Training outputs already exist; use subsequent evaluation/export steps, '
                  'or set MEPRAM_EXPERIMENT to a new directory for a fresh training run.')
        return existing
    output.mkdir(parents=True, exist_ok=True)
    # Preserve cell text, row ordering and missing-value representation exactly.
    with database.open(newline='') as src, (output / 'input.csv').open('w', newline='') as dst:
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dst, fieldnames=retained, extrasaction='ignore')
        writer.writeheader(); writer.writerows(reader)
    config_path = output / 'benchmark_config.yml'
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    manifest = dict(version=2, schema_version=SCHEMA_VERSION, training_mode='benchmark_modelling', benchmark_config=str(config_path),
                    benchmark_config_sha256=digest(config_path), runs=runs)
    (output / 'selected_runs.yml').write_text(yaml.safe_dump(manifest, sort_keys=False))
    plan = dict(version=3, schema_version=SCHEMA_VERSION, naming_contract={
                    'components': ['sepsis', 'etiology', 'resistance'],
                    'roles': {role: canonical_manifest_role(role) for role in ROLES}},
                budget_per_component=budget, original_union=union,
                training={'optuna_trials': trials, 'feature_selection': 'shap_rfecv'},
                original_union_count=len(union), predictors=predictors, support_columns=sorted(support),
                provisional=candidate_data['unions'][str(budget)]['provisional'],
                excluded_unmapped_or_outside_union=sorted(inputs - set(predictors)),
                selections=str(selections), selections_sha256=digest(selections),
                candidates_sha256=digest(candidates), feature_map=str(feature_map),
                feature_map_sha256=digest(feature_map), source_data_sha256=digest(database),
                input_sha256=digest(output / 'input.csv'), config_sha256=digest(config_path),
                manifest_sha256=digest(output / 'selected_runs.yml'),
                splits={r: c['split'] for r, c in contracts.items()},
                thresholds={r: s.get('threshold_strategy') for r, s in summaries.items()},
                cascades={area: cascade_contract(index, area)
                          for area in ('etiology', 'resistance')},
                allow_config_mismatch=allow_config_mismatch,
                note='Full modelling workflow: selected model configuration, Optuna tuning and SHAP RFECV within the frozen union. '
                     'Holdout is retained; prior model selection reused these data, so metrics are not independent validation.')
    (output / 'plan.json').write_text(json.dumps(plan, indent=2))
    return plan


def checked_plan(experiment):
    experiment = Path(experiment).resolve()
    plan = read(experiment / 'plan.json')
    for name, key in [('input.csv', 'input_sha256'), ('benchmark_config.yml', 'config_sha256'),
                      ('selected_runs.yml', 'manifest_sha256')]:
        if digest(experiment / name) != plan[key]:
            raise ValueError('Prepared experiment changed: ' + name)
    return experiment, plan


def training_args(experiment, plan, role):
    from mepram.modelling.cli import build_arg_parser
    split = plan['splits'][role]
    argv = ['--benchmark-training', '--benchmark-runs', str(experiment / 'selected_runs.yml'),
            '--benchmark-stage', role, '--database-file', str(experiment / 'input.csv'),
            '--output-dir', str(experiment / 'runs' / ('01-' + role)),
            '--random-state', str(split['random_state']),
            '--test-size', str(split['test_size']), '--cv-splits', str(split['cv_splits'])]
    if plan.get('training'):
        argv += ['--binary-trials', str(plan['training']['optuna_trials']),
                 '--optuna-storage', 'sqlite:///' + str(experiment / 'optuna.db') + '?timeout=120',
                 '--optuna-study-prefix', 'production_' + role]
    else:
        # Historical fixed-parameter experiments retain their recorded behavior.
        argv += ['--skip-optuna']
    config = yaml.safe_load((experiment / 'benchmark_config.yml').read_text())
    if config['data'].get('weight_column'):
        argv += ['--weight-column', config['data']['weight_column']]
    if role == 'sepsis':
        argv += ['--skip-level2', '--skip-level3']
    else:
        area = role.removesuffix('_subtype')
        cascade = plan['cascades'][area]
        if cascade is not None:
            if plan['splits']['gate'] != split:
                raise ValueError('Shared gate and endpoint require matching split settings')
            argv += ['--benchmark-gate-stage', 'gate', '--benchmark-stage2-cohort', cascade['training_cohort'],
                     '--benchmark-gate-negative-label', str(cascade['negative_label'])]
        strategy = plan['thresholds'][role] or ''
        if strategy.startswith('positive_recall_'):
            flag = '--l2-etiology-min-recall' if area == 'etiology' else '--l3-cef-min-recall'
            argv += [flag, strategy.removeprefix('positive_recall_')]
        elif strategy not in ('best_macro_f1', 'argmax'):
            raise ValueError('Unsupported threshold strategy: ' + strategy)
    return build_arg_parser().parse_args(argv)


def train(experiment, execute=False, dry_run=False):
    if execute and dry_run:
        raise ValueError('--execute and --dry-run cannot be combined')
    experiment, plan = checked_plan(experiment)
    destination = experiment / 'runs'
    if not execute:
        if destination.exists() and any(destination.iterdir()):
            raise FileExistsError('Training outputs already exist; submit from a new experiment directory')
        jobs = experiment / 'jobs'
        if jobs.exists():
            raise FileExistsError('A training job has already been created: ' + str(jobs))
        root = Path(__file__).resolve().parents[4]
        image = root / 'DOC/env_singularity_img.sif'
        if not image.is_file():
            raise FileNotFoundError('Training image is missing: ' + str(image))
        jobs.mkdir()
        package_path = root / 'DOC/bd-tools'
        script = jobs / 'top20_union.sbatch'
        script.write_text('\n'.join([
            '#!/usr/bin/env bash', '#SBATCH --job-name=mepram_top20_union',
            f'#SBATCH --output={experiment}/logs/%x_%j.out',
            f'#SBATCH --error={experiment}/logs/%x_%j.err',
            '#SBATCH --partition=long_idx', '#SBATCH --ntasks=1',
            '#SBATCH --cpus-per-task=4', '#SBATCH --mem=16G', '#SBATCH --time=48:00:00',
            'set -euo pipefail',
            'module load singularity',
            'singularity exec --cleanenv \\',
            f'    --bind {shlex.quote(str(root))}:{shlex.quote(str(root))} \\',
            f'    --pwd {shlex.quote(str(experiment))} \\',
            f'    --env PYTHONPATH={shlex.quote(str(package_path))} \\',
            f'    {shlex.quote(str(image))} \\',
            f'    python3 -m mepram.production.refit_union train {shlex.quote(str(experiment))} --execute',
            '']))
        script.chmod(0o755)
        logs = experiment / 'logs'; logs.mkdir(exist_ok=True)
        print(f'Created HPC training job: {script}')
        if dry_run or not shutil.which('sbatch'):
            print('Submit with: ' + shlex.join(['sbatch', str(script)]))
            return script
        import subprocess
        try:
            result = subprocess.run(['sbatch', str(script)], check=True, text=True,
                                    capture_output=True, cwd=experiment)
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f'Slurm submission failed; job script is ready at {script}: '
                               f'{exc.stderr.strip() or exc.stdout.strip()}') from exc
        print(result.stdout.strip())
        return script
    if destination.exists() and any(destination.iterdir()):
        raise FileExistsError('Training outputs already exist; submit from a new experiment directory')
    from mepram.modelling.modelling import run_training, train_benchmark_staged
    roles = ('sepsis', 'etiology_subtype', 'resistance_subtype')
    arguments = {role: training_args(experiment, plan, role) for role in roles}
    # Check contracts and actual input schemas before beginning expensive fits.
    from mepram.modelling.modelling import load_benchmark_selection
    from mepram.ml_benchmark.runner import _prepare_job_data
    for args in arguments.values():
        for role in args.benchmark_stage + ([args.benchmark_gate_stage] if args.benchmark_gate_stage else []):
            _, _, config, job, _, _ = load_benchmark_selection(args, role)
            prepared = _prepare_job_data(config, job)
            if not set(prepared['X'].columns).issubset(plan['predictors']):
                raise ValueError('Training input escaped the fixed union')
    # ``run_training`` is the legacy modelling entry point.  For the sepsis
    # role it deliberately receives --skip-level2/--skip-level3 because the
    # etiology and resistance components are trained below as separate roles.
    # Keep that implementation detail out of the production-level status by
    # reporting and validating each component explicitly.
    print('PRODUCTION COMPONENT 1/3: sepsis')
    run_training(arguments['sepsis'])
    sepsis_model = experiment / 'runs' / '01-sepsis' / 'level1_sepsis' / 'model.joblib'
    if not sepsis_model.is_file():
        raise RuntimeError('Sepsis production model was not created: ' + str(sepsis_model))
    print('  completed: ' + str(sepsis_model))
    gate = None
    gate_source = None
    for component_number, role in enumerate(('etiology_subtype', 'resistance_subtype'), start=2):
        args = arguments[role]
        print(f'PRODUCTION COMPONENT {component_number}/3: {role}')
        if args.benchmark_gate_stage:
            if gate is None:
                gate = train_benchmark_staged(args)
                gate_source = args.output_dir / 'stage1'
            else:
                train_benchmark_staged(args, shared_gate=(gate, gate_source))
        else:
            run_training(args)
        if args.benchmark_gate_stage:
            gate_models = sorted((args.output_dir / 'stage1').glob('target_*/model.joblib'))
            endpoint_models = sorted((args.output_dir / 'stage2').glob('target_*/model.joblib'))
            expected = tuple(gate_models + endpoint_models)
            if len(gate_models) != 1 or len(endpoint_models) != 1:
                raise RuntimeError(
                    f'{role} production stages are incomplete: '
                    f'expected one gate and one endpoint, found '
                    f'{len(gate_models)} and {len(endpoint_models)}')
        else:
            expected = tuple(sorted(args.output_dir.glob('target_*/model.joblib')))
            if len(expected) != 1:
                raise RuntimeError(
                    f'{role} production endpoint is incomplete: expected one model, '
                    f'found {len(expected)}')
        missing = [str(path) for path in expected if not path.is_file()]
        if missing:
            raise RuntimeError(f'{role} production model(s) were not created: {missing}')
        for path in expected:
            print('  completed: ' + str(path))
    print('PRODUCTION TRAINING COMPLETE: sepsis + direct etiology + staged resistance')


def evaluate(experiment, audit):
    from .collect_results import collect
    from .staged_selection import collect_cascades
    experiment, plan = checked_plan(experiment)
    if digest(Path(plan['feature_map'])) != plan['feature_map_sha256']:
        raise ValueError('Feature map changed since preparation')
    rows = collect(experiment / 'runs')
    # Current production plans contain one sepsis model, one direct etiology
    # endpoint, and the resistance gate plus endpoint.  The gate is shared by
    # the staged resistance workflow and is therefore represented once.
    if len(rows) != 4:
        raise ValueError('Expected four completed component directories: sepsis, etiology, resistance gate, and resistance endpoint')
    for row in rows:
        contract = read(Path(row['stage_dir']) / 'resolved_contract.json')
        if not set(contract['input_features']).issubset(plan['predictors']):
            raise ValueError('Fitted model uses inputs outside the frozen union')
    output = experiment / 'evaluation'; output.mkdir(exist_ok=True)
    inventory = output / 'inventory.json'
    inventory.write_text(json.dumps(dict(version=3, schema_version=SCHEMA_VERSION, candidates=rows,
                                         cascades=collect_cascades(experiment / 'runs', rows)), indent=2))
    target = yaml.safe_load((experiment / 'selected_runs.yml').read_text())['runs']['etiology_subtype']['target']
    select_targets(inventory, output / 'selections', 0., True, target)
    index = output / 'selections/target_selections.json'
    feature_path = output / 'selected_original_features.json'
    features(index, Path(plan['feature_map']), Path(audit), feature_path, True)
    evaluation_report(index, feature_path, output / 'evaluation_report.md', True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    prep = sub.add_parser('prepare')
    for name in ('selections', 'candidates', 'feature-map', 'source-config', 'database', 'output'):
        prep.add_argument('--' + name, type=Path, required=True)
    prep.add_argument('--budget', type=int, default=20)
    prep.add_argument('--trials', type=int, default=1000)
    prep.add_argument('--allow-config-mismatch', action='store_true',
                      help='Allow selected models trained with a different benchmark config hash; use only for intentional post-benchmark targets')
    for action in ('train', 'evaluate'):
        command = sub.add_parser(action)
        command.add_argument('experiment', type=Path)
        if action == 'train':
            command.add_argument('--execute', action='store_true', help='Run inside the submitted HPC job')
            command.add_argument('--dry-run', action='store_true', help='Create the HPC job without submitting it')
        if action == 'evaluate':
            command.add_argument('--audit', type=Path, required=True)
    args = vars(parser.parse_args()); action = args.pop('action')
    result = globals()[action](**args)
    if action == 'prepare':
        print(f"Prepared {result['original_union_count']} original variables, {len(result['predictors'])} predictor columns")
        if result['provisional']:
            print('Source rankings are provisional; unmapped/out-of-union predictors were excluded. See plan.json.')
    print('HPC job ready' if action == 'train' and not args['execute'] else action + ' complete')


if __name__ == '__main__':
    main()
