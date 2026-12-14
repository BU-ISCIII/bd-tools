"""Prepare full-data grouped training from selected benchmark runs; no fits."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .prepare_hpc import generate


def make_config(handoff, group_columns):
    if handoff.get('kind') != 'bacthecom_benchmark_training_handoff' or handoff.get('schema_version') != 1:
        raise ValueError('Expected benchmark training handoff schema version 1')
    selected = handoff['runs']
    if not selected:
        raise ValueError('Benchmark handoff has no selected runs')
    sources = {r['data']['input_csv'] for r in selected}
    if len(sources) != 1:
        raise ValueError('Selected runs must share one source CSV')
    config = json.loads((Path(__file__).parent/'config/training_config.json').read_text())
    if handoff.get('rfecv_step_fraction') is not None:
        config['rfecv']['step_fraction'] = float(handoff['rfecv_step_fraction'])
    perform_rfecv = handoff.get('perform_rfecv', 'nested')
    if perform_rfecv is True:
        perform_rfecv = 'nested'
    elif perform_rfecv is False:
        perform_rfecv = False
    elif perform_rfecv not in {'grouped', 'nested'}:
        raise ValueError("perform_rfecv must be false, 'grouped', or 'nested'")
    config['perform_rfecv'] = perform_rfecv
    cohort_hospitals = handoff.get('cohort_hospitals')
    if cohort_hospitals is not None:
        cohort_hospitals = [str(value).strip() for value in cohort_hospitals if str(value).strip()]
        if not cohort_hospitals:
            raise ValueError('cohort_hospitals must contain at least one hospital')
    config.update(data=sources.pop(), group_columns=list(group_columns), benchmark_handoff={
        'source_run': handoff['source_run'],
        'training_mode': 'full_data_cross_validation',
        'evaluation_scope': 'full eligible cohort; benchmark selection already used this source cohort'},
        benchmark_pipeline={'correlation_filter': {
            'enabled': True, 'threshold': 0.99, 'mode': 'report_then_drop'}},
        runs=[])
    calibration_config = config.setdefault('calibration_variants', {
        'enabled': True,
        'method': 'sigmoid',
        'cv': 3,
        'ensemble': True,
    })
    # Benchmark model factories retain their own weighting defaults. Their Optuna
    # spaces tune tree counts directly (no held-out early stopping).
    def run_order(r):
        # Put pooled-cohort jobs first so the generated training config and
        # Slurm array start with the all-hospital models.
        hospital = r.get('hospital')
        pooled = str(hospital).casefold() == 'all'
        return (0 if pooled else 1, str(r['target']['name']),
                int(r['selection']['rank']), str(r['name']))

    for r in sorted(selected, key=run_order):
        task_type = r['target'].get('task_type')
        variants = ['uncalibrated']
        if calibration_config.get('enabled', True) and task_type in {'binary', 'conditional_binary'}:
            variants.append('calibrated')
        source_algorithm = r['algorithm']
        base_algorithm = source_algorithm.removesuffix('_calibrated')
        for variant in variants:
            benchmark = copy.deepcopy(r)
            benchmark['algorithm'] = base_algorithm
            benchmark['training_variant'] = variant
            if cohort_hospitals and str(benchmark.get('hospital', '')).casefold() == 'all':
                benchmark['data']['hospital_filter'] = cohort_hospitals
                # A list denotes one pooled cohort. Joining the values would
                # make the filter search for a literal hospital named, for
                # example, "VR+VH+RS+RYC".
                benchmark['hospital'] = list(cohort_hospitals)
            # Keep the canonical episode key in all downstream artifacts and joins,
            # but make its non-predictor role explicit in the training handoff.
            feature_view = benchmark.get('feature_view')
            if isinstance(feature_view, dict):
                excluded = list(feature_view.get('exclude_columns', []))
                if 'episode_id' not in excluded:
                    excluded.append('episode_id')
                feature_view['exclude_columns'] = excluded
            feature_policy = benchmark.get('feature_policy') or {}
            benchmark['feature_policy'] = feature_policy
            feature_policy.setdefault('max_feature_missing_fraction', .5)
            calibration = dict(feature_policy.get('calibration') or {})
            if variant == 'calibrated':
                calibration.update({
                    'enabled': True,
                    'method': calibration_config.get('method', 'sigmoid'),
                    'cv': int(calibration_config.get('cv', 3)),
                    'ensemble': bool(calibration_config.get('ensemble', True)),
                })
            else:
                calibration['enabled'] = False
            feature_policy['calibration'] = calibration
            config['runs'].append({
                'name': f"full__{r['name']}__{variant}",
                'mode': 'TARGET',
                'target': r['target']['name'],
                'algorithm': base_algorithm,
                'seed': r['seed'],
                'benchmark': benchmark,
            })
    return config


def prepare(export_path, group_columns, hpc_config=None):
    path = Path(export_path).resolve()
    if path.is_dir():
        path /= 'selected_runs.json'
    root = path.parent
    config_path = root/'training_config.json'
    hpc_path = root/'hpc_config.json'
    if config_path.exists() or hpc_path.exists():
        raise FileExistsError('Training configs already exist; edit them and rerun the analysis lablog')
    cfg = make_config(json.loads(path.read_text()), group_columns)
    from .model_pipeline import validate_settings
    for run in cfg['runs']:
        validate_settings(run['benchmark'])
    hpc = json.loads(Path(hpc_config or Path(__file__).parent/'config/hpc_config.json').read_text())
    config_path.write_text(json.dumps(cfg, indent=2)+'\n')
    hpc_path.write_text(json.dumps(hpc, indent=2)+'\n')
    generate(config_path, hpc_path)
    import shlex
    source = Path(__file__).resolve().parents[2]
    (root/'lablog').write_text(
        '#!/bin/bash\nset -euo pipefail\n'
        'HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"\n'
        'export PYTHONPATH='+shlex.quote(str(source))+'"${PYTHONPATH:+:$PYTHONPATH}"\n'
        'exec "${PYTHON_BIN:-python3}" -m bacthecom.modelling.cli hpc '
        '--config "$HERE/training_config.json" --hpc-config "$HERE/hpc_config.json" "$@"\n'
    )
    (root/'lablog').chmod(0o775)
    (root/'TRAINING_README.md').write_text("""# Benchmark-selected full-data training

`training_config.json` contains the top benchmark runs per target and cohort.
Each direct benchmark run keeps its benchmark preprocessing and performs grouped
Optuna cross-validation over the full eligible cohort before fitting the final
model. Grouped RFECV is controlled by `perform_rfecv` in `training_config.json`.

Set `group_columns` to the patient identifier column(s) in the input CSV.
An episode ID is not sufficient when patients have repeated episodes.

Grouped validation folds keep each patient in one fold and balance target by hospital.
Binary targets use class labels; continuous targets use within-hospital quantile bins.
Sparse target/hospital combinations produce a clear split error.
Review `training`, `rfecv` and `hpc_config.json`, then:

```bash
bash lablog
bash _00_validate.sh
bash _01_run_models.sh
```

The two submission steps use Slurm. Setup itself submits nothing.
Keep or remove entries in `runs` to choose which full-data models to fit, then
regenerate launchers with `bash lablog` before submitting.

Benchmark selection already used this cohort. Binary targets optimize average
precision; continuous targets, including hospitalization duration, optimize
mean absolute error. Each run exports a full-data model and
predictions alongside grouped Optuna and RFECV histories.
See `DOC/bd-tools/bacthecom/modelling/README.md` for supported settings,
RFECV details, outputs and prediction commands.
""")
    print(f'Prepared {len(cfg["runs"])} full-data runs in {root}; no jobs submitted.')
    return root
