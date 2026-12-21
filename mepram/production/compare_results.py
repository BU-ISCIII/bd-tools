"""Compare original selected components/cascades with fixed-union production refits."""
import argparse
import csv
import json
from pathlib import Path

from .evaluate_targets import read, digest
from mepram.schema import (SCHEMA_VERSION, canonical_scope as schema_scope,
                           canonical_manifest_role, canonical_target_role,
                           evaluation_type)

METRICS = ('average_precision', 'roc_auc', 'f1_macro', 'precision_macro', 'recall_macro',
           'precision_class_1', 'recall_class_1', 'accuracy')
ALIASES = {'average_precision': 'pr_auc', 'f1_macro': 'macro_f1',
           'precision_macro': 'precision', 'recall_macro': 'recall'}

# Canonical comparison scopes.  The raw selection roles are retained in the
# source files, but the comparison report names make the evaluation cohort
# explicit: a subtype is conditional, whereas a cascade includes gate misses.
SCOPE_NAMES = {
    'sepsis': 'sepsis',
    'gate': 'infection_gate',
    'etiology_subtype': 'etiology_subtype',
    'resistance_subtype': 'resistance_subtype_conditional',
    'etiology_cascade': 'etiology_cascade_full',
    'resistance_cascade': 'resistance_cascade_full',
}
PRIMARY_SCOPES = {'sepsis', 'infection_gate', 'etiology_subtype', 'resistance_cascade_full'}


def canonical_scope(name):
    return SCOPE_NAMES.get(name, schema_scope(name))


def evaluations(index):
    data = read(index)
    result = {}
    for entry in data['targets']:
        if entry['status'] != 'selected':
            raise ValueError('Incomplete selection index')
        role = entry['role']; row = entry['result']['selected']; stage = Path(row['stage_dir'])
        if digest(stage/'summary.json') != row['summary_sha256']:
            raise ValueError('Selected summary changed: ' + str(stage))
        summary = read(stage/'summary.json')
        metrics = dict(row.get('holdout_metrics') or summary.get('metrics') or {})
        for metric in METRICS:
            if metric not in metrics:
                metrics[metric] = summary.get(metric, summary.get(ALIASES.get(metric, metric)))
        candidates = sorted(stage.glob('predictions*.csv'))
        prediction = candidates[0] if len(candidates) == 1 else None
        conditional = False
        if prediction is not None and role.endswith('_subtype'):
            with prediction.open(newline='') as stream:
                conditional = 'gate_positive' in (next(csv.reader(stream), []))
        if role == 'sepsis' and prediction is not None:
            # Legacy sepsis summaries omit these metrics, but retain the true and
            # predicted class for every holdout row in predictions.csv.
            metrics.update({key: value for key, value in
                            binary_metrics_from_predictions(prediction).items()
                            if metrics.get(key) is None})
        result[canonical_scope(role)] = dict(source_scope=role,
                            canonical_role=schema_scope(role), target_role=canonical_manifest_role(role),
                            target=row['target'], metrics=metrics, row=row,
                            prediction=prediction,
                            conditional=conditional, threshold=summary.get('threshold'))
    for area, cascade in data.get('staged_selection', {}).items():
        if area not in ('etiology', 'resistance'):
            continue
        # Direct endpoints have no cascade record (None, or a metadata
        # dictionary without run_dir). Baseline manifests may store a staged
        # cascade as its run directory string; production manifests store the
        # richer cascade dictionary.
        if cascade is None:
            continue
        if isinstance(cascade, str):
            run = Path(cascade)
            aggregate = read(run/'aggregate_summary.json')
            cascade = dict(run_dir=str(run),
                           aggregate_sha256=digest(run/'aggregate_summary.json'),
                           target=aggregate['stage2']['target'],
                           final_metrics=aggregate['cascade']['metrics'])
        elif not isinstance(cascade, dict) or 'run_dir' not in cascade:
            continue
        run = Path(cascade['run_dir'])
        if digest(run/'aggregate_summary.json') != cascade['aggregate_sha256']:
            raise ValueError('Selected cascade summary changed: ' + str(run))
        raw_scope = area+'_cascade'
        component_rows = [result[key]['row'] for key in
                          ('infection_gate', 'resistance_subtype_conditional') if key in result]
        input_counts = {row.get('n_api_inputs') for row in component_rows
                        if row.get('n_api_inputs') is not None}
        result[canonical_scope(raw_scope)] = dict(source_scope=raw_scope,
            canonical_role=schema_scope(raw_scope), target_role=canonical_target_role(cascade['target']),
            target=cascade['target'], metrics=cascade['final_metrics'],
            prediction=run/'cascade_predictions.csv', conditional=False,
            row={'n_api_inputs': next(iter(input_counts)) if len(input_counts) == 1 else None},
            threshold=None)
    return result


def binary_metrics_from_predictions(path):
    """Extract positive-class precision/recall and accuracy from binary predictions."""
    with Path(path).open(newline='') as stream:
        reader = csv.DictReader(stream)
        if not {'true', 'pred'}.issubset(reader.fieldnames or []):
            return {}
        pairs = [(int(row['true']), int(row['pred'])) for row in reader
                 if row.get('true') not in (None, '') and row.get('pred') not in (None, '')]
    if not pairs or any(y not in (0, 1) or pred not in (0, 1) for y, pred in pairs):
        return {}
    tp = sum(y == 1 and pred == 1 for y, pred in pairs)
    fp = sum(y == 0 and pred == 1 for y, pred in pairs)
    positives = sum(y == 1 for y, _ in pairs)
    return {
        'precision_class_1': tp / (tp + fp) if tp + fp else 0.0,
        'recall_class_1': tp / positives if positives else 0.0,
        'accuracy': sum(y == pred for y, pred in pairs) / len(pairs),
    }


def cohort(item):
    path = item['prediction']
    if path is None or not path.is_file():
        return None
    with path.open() as stream:
        reader = csv.DictReader(stream)
        columns = reader.fieldnames or []
        identifier = next((c for c in ('person_id','row_index') if c in columns), None)
        truth = next((c for c in ('true','y_true') if c in columns), None)
        if identifier is None or truth is None:
            return None
        records = {}
        for row in reader:
            if item['conditional'] and 'gate_positive' in row and row['gate_positive'].lower() not in ('true','1'):
                continue
            key = row[identifier]
            if key in records:
                raise ValueError('Duplicate prediction row identifier: ' + str(path))
            records[key] = row[truth]
        return identifier, records


def compare(original, production, output, plan=None, baseline_name='04-EVALUATION full-feature selection',
            production_name='05-PRODUCTION top20_union refit'):
    original, production, output = map(Path, (original, production, output))
    if not production.is_file():
        raise FileNotFoundError('Production selections missing; run _02_train_models.sh and _03_evaluate_models.sh first')
    provenance = read(plan) if plan else {}
    if plan and provenance['selections_sha256'] != digest(original):
        raise ValueError('Original selections differ from the fixed-union preparation')
    if plan:
        # Positional row IDs are valid only when preparation preserved the source row order.
        input_file = Path(plan).parent/'input.csv'
        if digest(input_file) != provenance['input_sha256']:
            raise ValueError('Restricted input CSV changed since preparation')
    before, after = evaluations(original), evaluations(production)
    if set(before) != set(after):
        raise ValueError('Original and production evaluation scopes differ')
    records, scopes = [], []
    for name in before:
        full, reduced = before[name], after[name]
        if plan and full['row'].get('data_sha256'):
            if full['row'].get('data_sha256') != provenance['source_data_sha256'] or reduced['row'].get('data_sha256') != provenance['input_sha256']:
                raise ValueError('Comparison models do not match frozen source/restricted data: '+name)
        if full['target'] != reduced['target']:
            raise ValueError('Target mismatch: ' + name)
        left, right = cohort(full), cohort(reduced)
        status = 'unverified'
        if left is not None and right is not None and left[0] == right[0]:
            positional_verified = left[0] != 'row_index' or bool(plan)
            if positional_verified:
                status = 'same_rows_and_labels' if left[1] == right[1] else 'different_rows_or_labels'
        comparison_class = 'primary' if name in PRIMARY_SCOPES else 'diagnostic'
        scopes.append(dict(scope=name, source_scope=full['source_scope'],
            schema_version=SCHEMA_VERSION, canonical_role=full['canonical_role'],
            target_role=full['target_role'], target=full['target'],
            comparison_class=comparison_class,
            evaluation_type=('conditional_subtype' if full['conditional'] else
                             evaluation_type(name)),
            cohort_status=status,
            original_rows=len(left[1]) if left else None, production_rows=len(right[1]) if right else None,
            original_input_count=full['row'].get('n_api_inputs'), production_input_count=reduced['row'].get('n_api_inputs'),
            original_model_features=full['row'].get('n_model_features'), production_model_features=reduced['row'].get('n_model_features'),
            original_threshold=full['threshold'], production_threshold=reduced['threshold']))
        for metric in METRICS:
            old, new = full['metrics'].get(metric), reduced['metrics'].get(metric)
            comparable = status == 'same_rows_and_labels' and old is not None and new is not None
            records.append(dict(scope=name, source_scope=full['source_scope'],
                                schema_version=SCHEMA_VERSION,
                                canonical_role=full['canonical_role'], target_role=full['target_role'],
                                comparison_class=comparison_class, target=full['target'], metric=metric, original=old, production=new,
                                delta=new-old if comparable else None,
                                loss=old-new if comparable else None, cohort_status=status))
    result = dict(version=3, schema_version=SCHEMA_VERSION, baseline_name=baseline_name, production_name=production_name,
                  original_selections_sha256=digest(original),
                  production_selections_sha256=digest(production), scopes=scopes, metrics=records,
                  primary_scopes=sorted(PRIMARY_SCOPES),
                  diagnostic_scopes=sorted(set(s['scope'] for s in scopes) - PRIMARY_SCOPES),
                  comparison_basis=dict(baseline='04-EVALUATION full-feature selected models',
                                        production='05-PRODUCTION models refit on the frozen top-20 union',
                                        primary_metric_scope='full endpoint/cascade cohorts',
                                        conditional_metrics='diagnostic only when gate-routed cohorts differ'),
                  note='Delta = production minus original; negative means lower performance. Loss = original minus production. '
                       'Canonical scopes distinguish conditional subtype metrics from full-cascade metrics. '
                       'Deltas are withheld for unverified/different cohorts. Conditional stage-2 cohorts can change with the gate; '
                       'use full-cascade metrics for endpoint comparisons. These are development comparisons, not statistical power or independent validation.')
    output.mkdir(parents=True, exist_ok=True)
    (output/'comparison.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    with (output/'comparison.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)
    def value(v):
        return '—' if v is None else f'{v:.4f}' if isinstance(v, float) else str(v)
    lines = [f'# {baseline_name} versus {production_name}', '',
             f'**Baseline:** {baseline_name}', '', f'**Production:** {production_name}', '',
             result['note'], '',
             '## Primary full-feature versus top-20-union comparison', '',
             'These scopes are the headline comparison: the 04-EVALUATION full-feature models versus the 05-PRODUCTION models refit using the frozen top-20 union. For resistance, the primary endpoint metric is the full gate-to-resistance cascade.', '',
             '| Scope | Evaluation | Cohort check | Original rows | Production rows | Original inputs | Production inputs |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for s in scopes:
        if s['comparison_class'] != 'primary':
            continue
        lines.append('| '+' | '.join(value(s[k]) for k in ('scope','evaluation_type','cohort_status','original_rows','production_rows','original_input_count','production_input_count'))+' |')
    lines += ['', '| Scope | Metric | Original | Production | Delta | Loss |', '| --- | --- | --- | --- | --- | --- |']
    for row in records:
        if row['comparison_class'] != 'primary':
            continue
        lines.append('| '+' | '.join(value(row[k]) for k in ('scope','metric','original','production','delta','loss'))+' |')
    lines += ['', '## Diagnostic conditional-stage comparison', '',
              'The conditional resistance subtype is shown separately. It is trained and evaluated only on gate-positive patients; because the full-feature and top-20-union gates route different patients, these values are descriptive and their deltas are intentionally withheld.', '',
              '| Scope | Evaluation | Cohort check | Original rows | Production rows |',
              '| --- | --- | --- | --- | --- |']
    for s in scopes:
        if s['comparison_class'] == 'diagnostic':
            lines.append('| '+' | '.join(value(s[k]) for k in ('scope','evaluation_type','cohort_status','original_rows','production_rows'))+' |')
    lines += ['', '| Scope | Metric | Original | Production | Delta | Loss |', '| --- | --- | --- | --- | --- | --- |']
    for row in records:
        if row['comparison_class'] == 'diagnostic':
            lines.append('| '+' | '.join(value(row[k]) for k in ('scope','metric','original','production','delta','loss'))+' |')
    (output/'comparison.md').write_text('\n'.join(lines)+'\n')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('original','production','output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--plan', type=Path, help='Frozen union plan verifying original selection and positional row identity')
    parser.add_argument('--baseline-name', default='04-EVALUATION full-feature selection',
                        help='Human-readable label for the full-feature baseline model selection')
    parser.add_argument('--production-name', default='05-PRODUCTION top20_union refit',
                        help='Human-readable label for the top-20 union production refit')
    args = parser.parse_args()
    compare(**vars(args))
    print('Comparison saved: '+str(args.output/'comparison.md'))


if __name__ == '__main__':
    main()
