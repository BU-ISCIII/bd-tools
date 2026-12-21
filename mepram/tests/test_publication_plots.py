"""Training-output discovery, cohort labels and publication panel regression checks."""
import json
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from mepram.modelling import plot_results as plots


def write_summary(path, target):
    path.mkdir(parents=True, exist_ok=True)
    (path / 'summary.json').write_text(json.dumps({'target': target, 'classes': ['no', 'yes']}))


def test_discovery_accepts_training_tree_and_arbitrary_run_names(tmp_path):
    run = tmp_path / '02-ETIOLOGY' / 'custom_run'
    write_summary(run / 'stage1' / 'target_infected_yes_no', 'infected_yes_no')
    write_summary(run / 'stage2' / 'target_resultado_inf_gnbselected_binary', 'resultado_inf_gnbselected_binary')
    (run / 'aggregate_summary.json').write_text('{}')
    assert plots.discover_run_directories(tmp_path) == [run]
    assert plots.discover_run_directories(run) == [run]
    assert len(plots.discover_stage_results(run)) == 2


def test_gate_target_overrides_resistance_run_name(tmp_path):
    run = tmp_path / 'resistance_staged'
    gate = run / 'stage1' / 'target_infected_yes_no_wother_cultures'
    write_summary(gate, 'infected_yes_no_wother_cultures')
    assert plots._target_kind('stage1/target_infected_yes_no_wother_cultures', gate/'predictions.csv', run) == 'culture_gate'


def test_subtype_filter_and_cascade_full_cohort(tmp_path):
    run = tmp_path
    stage = run/'stage2'/'target_example'
    stage.mkdir(parents=True)
    frame = pd.DataFrame({'true': ['no', 'yes', 'no', 'yes'], 'predicted': ['no', 'yes', 'yes', 'no'],
                          'proba_no': [.9, .1, .2, .7], 'proba_yes': [.1, .9, .8, .3],
                          'gate_positive': [False, True, True, False]})
    path=stage/'predictions.csv'; frame.to_csv(path,index=False)
    summary={'classes':['no','yes']}
    with patch.object(plots,'_publication_panel',return_value=[]) as panel, \
         patch.object(plots,'_plot_confusion',return_value=[]), \
         patch.object(plots,'_plot_curves',return_value=[]):
        plots.process_prediction_file('stage2/target_example',stage,path,summary,run,tmp_path/'out',72,'png')
        assert len(panel.call_args.args[0]) == 2
        cascade=run/'cascade_predictions.csv';frame.to_csv(cascade,index=False)
        plots.process_prediction_file('cascade',run,cascade,summary,run,tmp_path/'out',72,'png')
        assert len(panel.call_args.args[0]) == 4


def test_publication_panel_exports_vector_raster_and_calibration(tmp_path):
    frame=pd.DataFrame({'true':[0,1,0,1], 'predicted':[0,1,1,1],
                        'proba_0':[.9,.2,.3,.1], 'proba_1':[.1,.8,.7,.9]})
    paths=plots._publication_panel(frame,{'classes':['0','1']},'Sepsis',tmp_path,72,'both')
    assert {Path(p).suffix for p in paths} == {'.png','.pdf'}
    assert all(Path(p).stat().st_size > 100 for p in paths)
    assert (tmp_path/'performance/calibration_points.csv').is_file()


def test_legacy_single_probability_column(tmp_path):
    frame=pd.DataFrame({'true':[0,1,0,1], 'pred':[0,1,0,1], 'proba':[.1,.8,.3,.9]})
    paths=plots._publication_panel(frame,{'classes':['0','1']},'Legacy sepsis',tmp_path,72,'png')
    assert len(paths)==1


def test_binary_stages_have_curves_and_only_components_have_density(tmp_path):
    import argparse
    run = tmp_path / 'run'
    frame = pd.DataFrame({'true': ['no', 'yes', 'no', 'yes'],
                          'predicted': ['no', 'yes', 'yes', 'no'],
                          'proba_no': [.9, .1, .2, .7], 'proba_yes': [.1, .9, .8, .3],
                          'gate_positive': [False, True, True, False]})
    for stage in ('stage1', 'stage2'):
        directory = run / stage / 'target_endpoint'
        write_summary(directory, 'endpoint')
        frame.to_csv(directory / 'predictions.csv', index=False)
    (run / 'aggregate_summary.json').write_text(json.dumps({
        'stage2': {'target': 'endpoint', 'classes': ['no', 'yes']}}))
    frame.to_csv(run / 'cascade_predictions.csv', index=False)
    output = run / 'plots'
    plots.process_run(run, output, argparse.Namespace(dpi=40, fmt='png'))
    for stage in ('stage1/target_endpoint', 'stage2/target_endpoint'):
        performance = output / stage / 'performance'
        assert list(performance.glob('*_roc_curve.png'))
        assert list(performance.glob('*_pr_curve.png'))
        assert list(performance.glob('*_probability_density.png'))
    final_performance = output / 'performance'
    assert list(final_performance.glob('*_roc_curve.png'))
    assert list(final_performance.glob('*_pr_curve.png'))
    assert not list(final_performance.glob('*_probability_density.png'))
    assert not (output / 'cascade').exists()
    manifest = json.loads((output / 'plot_manifest.json').read_text())
    assert manifest['n_plots'] == len(list(output.rglob('*.png')))
