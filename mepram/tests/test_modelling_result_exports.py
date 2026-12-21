"""Results discovery, feature ranking and plot/report entry points."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mepram.modelling.result_artifacts import export_feature_ranking, discover_runs
from mepram.modelling.plot_results import process_run
from mepram.modelling.report_results import write_report_pair


def test_calibrated_rankings_average_all_members(tmp_path):
    model = SimpleNamespace(calibrated_classifiers_=[
        SimpleNamespace(estimator=SimpleNamespace(feature_importances_=np.array([.9, .1]))),
        SimpleNamespace(estimator=SimpleNamespace(feature_importances_=np.array([.3, .7])))])
    export_feature_ranking(model, ['a', 'b'], tmp_path)
    table = pd.read_csv(tmp_path / 'feature_importance.csv')
    np.testing.assert_allclose(table.importance, [.6, .4])
    assert table.feature.tolist() == ['a', 'b']


def test_scope_report_and_staged_multiclass_plots(tmp_path):
    run = tmp_path / '01-example__training'
    stage = run / 'stage2/target_endpoint'
    stage.mkdir(parents=True)
    summary = {'target': 'endpoint', 'model': 'random_forest', 'classes': ['A', 'B', 'C'],
               'metrics': {'accuracy': .75, 'f1_macro': .7}, 'test_rows': 3}
    (stage / 'summary.json').write_text(json.dumps(summary))
    (run / 'aggregate_summary.json').write_text(json.dumps({'stage2': summary,
         'cascade': {'test_rows': 4, 'metrics': {'accuracy': .5}}}))
    predictions = pd.DataFrame({'true': ['A', 'B', 'C', 'A'], 'predicted': ['A', 'B', 'C', 'B'],
                                'proba_A': [.8, .1, .1, .1], 'proba_B': [.1, .8, .1, .8],
                                'proba_C': [.1, .1, .8, .1], 'gate_positive': [True, True, True, False]})
    predictions.to_csv(stage / 'predictions.csv', index=False)
    predictions.to_csv(run / 'cascade_predictions.csv', index=False)
    export_feature_ranking(SimpleNamespace(feature_importances_=np.array([.1, .9])), ['f1', 'f2'], stage)
    assert discover_runs(tmp_path) == [run]
    output = run / 'plots'
    count = process_run(run, output, argparse.Namespace(dpi=50, fmt='png'))
    assert count >= 7
    assert (output / 'stage2/target_endpoint/performance/roc_multiclass.png').exists()
    assert (output / 'performance/pr_multiclass.png').exists()
    manifest = json.loads((output / 'plot_manifest.json').read_text())
    assert manifest['n_plots'] == len(list(output.rglob('*.png')))
    report, _ = write_report_pair(tmp_path, tmp_path / 'README.md')
    text = report.read_text()
    assert 'stage2/target_endpoint' in text and 'full_endpoint_holdout' in text
    assert 'top20_features.csv' in text and 'f2' in text
    assert 'roc_multiclass.png' in text
    comparison = pd.read_csv(tmp_path / 'model_comparison.csv')
    assert comparison.stage.tolist() == ['stage2/target_endpoint', 'cascade']
