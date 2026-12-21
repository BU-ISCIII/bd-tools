"""Common exports and discovery for legacy, direct and staged modelling results."""
from pathlib import Path
import json
import os

import joblib
import numpy as np
import pandas as pd


def read_json(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def discover_runs(root):
    root = Path(root)
    if (any(root.glob('level*/summary.json')) or
            any(root.glob('target_*/summary.json')) or
            (root / 'stage1').is_dir() or (root / 'summary.json').is_file()):
        return [root]
    return sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith('01-') and
                  (any(p.glob('level*/summary.json')) or any(p.glob('target_*/summary.json')) or
                   any(p.rglob('target_*/summary.json')) or
                   (p / 'stage1').is_dir() or (p / 'summary.json').is_file()))


def discover_stages(run):
    stages = {p.parent for p in run.rglob('summary.json')
              if 'plots' not in p.relative_to(run).parts and not read_json(p).get('skipped')}
    stages.update(p.parent for p in run.rglob('estimator_metadata.json'))
    return sorted(stages)


def _importance(model):
    if hasattr(model, 'calibrated_classifiers_'):
        values = [_importance(c.estimator) for c in model.calibrated_classifiers_]
        if any(v is None for v in values):
            return None
        return np.mean([v[0] for v in values], axis=0), 'mean_calibrated_base_' + values[0][1]
    if hasattr(model, 'model_'):
        return _importance(model.model_)
    if hasattr(model, 'feature_importances_'):
        return np.asarray(model.feature_importances_, dtype=float), 'estimator_feature_importance'
    if hasattr(model, 'coef_'):
        return np.abs(np.atleast_2d(model.coef_)).mean(axis=0), 'mean_absolute_coefficient'
    return None


def export_feature_ranking(model, features, folder):
    """Rank fitted-model contributions without consulting holdout outcomes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    result = _importance(model)
    if result is None:
        return False
    values, method = result
    if len(values) != len(features) or not np.isfinite(values).all():
        raise ValueError('Feature importance does not align with fitted model features')
    frame = pd.DataFrame({'feature': features, 'importance': values})
    frame = frame.sort_values(['importance', 'feature'], ascending=[False, True]).reset_index(drop=True)
    frame.insert(0, 'rank', np.arange(1, len(frame) + 1))
    frame['method'] = method
    frame['source'] = 'training_fitted_model'
    frame.to_csv(folder / 'feature_importance.csv', index=False)
    frame.head(20).to_csv(folder / 'top20_features.csv', index=False)
    (folder / 'top20_features.json').write_text(json.dumps({
        'features': frame.head(20).feature.tolist(), 'method': method,
        'feature_space': 'transformed_model_inputs', 'source': 'training_fitted_model',
        'note': 'Candidate shortlist, not a retrained 20-feature model. Importance is not causal or a per-feature performance score; refit selection inside training folds.'}, indent=2))
    return True


def export_legacy_estimator(model, X_train, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, folder / 'estimator.joblib')
    (folder / 'estimator_metadata.json').write_text(json.dumps({
        'input_kind': 'legacy_preprocessed_matrix', 'features': list(X_train.columns),
        'note': 'Requires the same legacy preprocessing and feature order; this is not a raw-input pipeline.'}, indent=2))
    export_feature_ranking(model, list(X_train.columns), folder)


def prepare_run_artifacts(run):
    """Backfill tables from saved pipelines, without retraining or changing metrics."""
    for stage in discover_stages(run):
        pipeline = stage / 'pipeline.joblib'
        if pipeline.is_file() and not (stage / 'feature_importance.csv').exists():
            model = joblib.load(pipeline)
            export_feature_ranking(model[-1], list(model[:-1].get_feature_names_out()), stage)
        if pipeline.is_file() and (stage / 'benchmark_provenance.json').is_file() and not (stage / 'model.joblib').exists():
            from .prediction_models import export_prediction_model
            export_prediction_model(stage)
    records = []
    for stage in discover_stages(run):
        summary = read_json(stage / 'summary.json')
        provenance = read_json(stage / 'benchmark_provenance.json')
        selection = provenance.get('selection', {})
        metrics = summary.get('metrics', summary)
        row = {'run': run.name, 'stage': str(stage.relative_to(run)),
               'target': summary.get('target', selection.get('target', '')),
               'model': summary.get('model', selection.get('model', '')),
               'feature_view': summary.get('feature_view', selection.get('feature_view', '')),
               'evaluation_cohort': 'predicted_gate_positive' if 'stage2' in stage.relative_to(run).parts else 'stage_holdout',
               'threshold': summary.get('threshold'), 'test_rows': summary.get('test_rows')}
        for name, value in metrics.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                row[name] = value
        for old, new in [('pr_auc', 'average_precision'), ('macro_f1', 'f1_macro')]:
            if old in row and new not in row:
                row[new] = row[old]
        records.append(row)
    cascade = read_json(run / 'aggregate_summary.json').get('cascade')
    if cascade:
        records.append({'run': run.name, 'stage': 'cascade', 'evaluation_cohort': 'full_endpoint_holdout',
                        'test_rows': cascade.get('test_rows'), **cascade.get('metrics', {})})
    pd.DataFrame(records).to_csv(run / 'performance_summary.csv', index=False)
    return records


def render_results(root, output):
    """A report and comparison CSV that retain model, stage and cohort identity."""
    root, output = Path(root), Path(output)
    lines = ['# Modelling results', '',
             'Feature rankings use training-fitted model importance. Top-20 lists are candidates for refitting, not validated reduced models.', '',
             'Stage-2 metrics condition on gate-positive patients. Compare full-cascade metrics too; gate-positive cohorts differ between models.', '']
    rows = []
    def link(path, label=None):
        return f'[{label or path.name}]({os.path.relpath(path, output.parent).replace(os.sep, "/")})'
    for run in discover_runs(root):
        current_rows = prepare_run_artifacts(run)
        rows.extend(current_rows)
        lines += [f'## {run.name}', '', link(run / 'performance_summary.csv', 'Performance metrics (CSV)'), '']
        lines += ['| Stage | Evaluation cohort | ROC AUC | Average precision | Macro F1 |', '| --- | --- | --- | --- | --- |']
        for row in current_rows:
            lines += [f"| {row['stage']} | {row['evaluation_cohort']} | {row.get('roc_auc', '—')} | {row.get('average_precision', row.get('average_precision_ovr_macro', '—'))} | {row.get('f1_macro', '—')} |"]
        lines += ['']
        for stage in discover_stages(run):
            lines += [f'### {stage.relative_to(run)}', '']
            summary = read_json(stage / 'summary.json')
            metrics = summary.get('metrics', summary)
            lines += ['| Metric | Value |', '| --- | --- |']
            lines += [f'| {k} | {v:.5g} |' for k, v in metrics.items()
                      if isinstance(v, (int, float)) and not isinstance(v, bool)]
            lines += ['']
            for name in ['summary.json', 'resolved_contract.json', 'benchmark_provenance.json', 'pipeline.joblib',
                         'model.joblib', 'estimator.joblib', 'estimator_metadata.json', 'model_metadata.json',
                         'feature_importance.csv', 'top20_features.csv', 'top20_features.json']:
                path = stage / name
                if path.is_file():
                    lines += ['- ' + link(path)]
            ranking = stage / 'top20_features.csv'
            if ranking.is_file():
                df = pd.read_csv(ranking)
                lines += ['', f"Feature importance method: `{df.method.iloc[0]}`." if len(df) else '', '',
                          '| Rank | Feature | Importance |', '| --- | --- | --- |']
                lines += [f'| {r.rank} | {str(r.feature).replace("|", "&#124;")} | {r.importance:.5g} |'
                          for r in df.itertuples()]
            else:
                lines += ['', 'Training-based feature ranking is unavailable for this older export.']
            lines += ['']
        for name in ['cascade_model.joblib', 'cascade_predictions.csv', 'aggregate_summary.json']:
            if (run / name).is_file():
                lines += ['- ' + link(run / name)]
        for plot in sorted((run / 'plots').rglob('*.png')):
            lines += ['', '!' + link(plot, str(plot.relative_to(run / 'plots')))]
        lines += ['']
    pd.DataFrame(rows).to_csv(output.parent / 'model_comparison.csv', index=False)
    lines += [link(output.parent / 'model_comparison.csv', 'All model/stage metrics (CSV)'), '']
    output.write_text('\n'.join(lines))
