"""Run with PYTHONPATH=../../DOC/bd-tools python -m unittest mepram.production.test_evaluate_targets."""
import json
from pathlib import Path
import tempfile
import unittest

from mepram.production.evaluate_targets import select_targets, evaluation_report, digest


class EvaluationTests(unittest.TestCase):
    def test_selects_exactly_four_and_records_pairs(self):
        from mepram.production.staged_selection import choose_pair
        base = dict(staged=False, data_sha256='data', target_contract={'name': 'x'},
                    patient_split_sha256='split', cv_assignments_sha256='folds',
                    model_sha256='model', metadata_sha256='metadata', contract_sha256='contract',
                    n_model_features=20, holdout_metrics={})
        sepsis = dict(base, target='sepsis', stage_dir='sepsis', cv_average_precision=.8)
        def cascade(target, name, score, gate='same'):
            return dict(status='available', target=target, run_dir=name, gate_signature=gate,
                        gate=dict(base, target='infection', stage_dir='gate', staged=True),
                        subtype=dict(base, target=target, stage_dir=name, staged=True),
                        final_metrics={'average_precision': score},
                        subtype_metrics={'average_precision': 1-score},
                        gate_metrics={'average_precision': .8})
        etiology = cascade('resultado_inf_gnbselected_binary', 'e', .8)
        weaker = cascade('resultado_inf_gnbselected_binary', 'weak', .5)
        resistance = cascade('resistente_cefalosporina', 'r', .7)
        incompatible = cascade('resistente_cefalosporina', 'bad', .99, 'other')
        cascades = [etiology, weaker, resistance, incompatible]
        pair, comparisons = choose_pair(cascades, etiology['target'], 0)
        self.assertEqual(pair['etiology']['run_dir'], 'e')
        self.assertEqual(pair['resistance']['run_dir'], 'r')
        self.assertEqual(len(comparisons), 2)
        with self.assertRaisesRegex(ValueError, 'compatible'):
            choose_pair([etiology, incompatible], etiology['target'])
        with self.assertRaises(ValueError):
            choose_pair(cascades, etiology['target'], gate_weight=float('nan'))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); inventory = root/'inventory.json'
            for row in [sepsis] + [c[role] for c in cascades for role in ('gate', 'subtype')]:
                stage = root / row['stage_dir']
                stage.mkdir(exist_ok=True)
                row['stage_dir'] = str(stage)
            inventory.write_text(json.dumps({'candidates': [sepsis], 'cascades': cascades}))
            result = select_targets(inventory, root/'selections', .01, False)
            self.assertEqual([e['role'] for e in result['targets']],
                             ['sepsis', 'gate', 'etiology_subtype', 'resistance_subtype'])
            self.assertEqual(select_targets(inventory, root/'selections', .01, False), result)
            self.assertEqual(result['staged_selection']['evaluation_partition'], 'holdout_reused_for_selection')
            for entry in result['targets']:
                link = root/'selections'/(entry['role'] + '_selected')
                self.assertTrue(link.is_symlink())
                self.assertEqual(link.resolve(), Path(entry['result']['selected']['stage_dir']))

    def test_run_links_include_plots_and_protect_existing_directories(self):
        from mepram.production.evaluate_targets import selected_run_links
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root/'training'/'run'
            stage = run/'stage1'/'target_gate'
            stage.mkdir(parents=True)
            (run/'plots').mkdir()
            entry = dict(role='gate', result={'selected': {'stage_dir': str(stage)}})
            output = root/'selections'
            selected_run_links([entry], output)
            link = output/'gate_selected'
            self.assertEqual(link.resolve(), run)
            self.assertTrue((link/'plots').is_dir())
            selected_run_links([entry], output)
            other = root/'other'; other.mkdir()
            link.unlink(); link.symlink_to(other)
            with self.assertRaises(FileExistsError):
                selected_run_links([entry], output)
            selected_run_links([entry], output, overwrite=True)
            self.assertEqual(link.resolve(), run)
            link.unlink(); link.mkdir()
            with self.assertRaisesRegex(FileExistsError, 'non-symlink'):
                selected_run_links([entry], output, overwrite=True)

    def test_candidate_unions_and_metric_lineage(self):
        from unittest.mock import patch
        from mepram.production.evaluate_targets import features
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            entries = []
            for role in ('sepsis', 'gate', 'etiology_subtype', 'resistance_subtype'):
                stage = root/role; stage.mkdir()
                (stage/'model_metadata.json').write_text(json.dumps({'input_features': ['shared', role]}))
                entries.append(dict(role=role, target=role, group=role, status='selected',
                    result={'selected': {'stage_dir': str(stage), 'holdout_metrics': {'average_precision': .8}}}))
            index=root/'index.json'; index.write_text(json.dumps({'targets': entries}))
            mapping=root/'map.json'; mapping.write_text(json.dumps({'transformed_to_original': {}}))
            audit=root/'audit.json'; audit.write_text('[]')
            def ranking(stage, *args):
                return dict(top_features={str(n): ['shared', stage.name] for n in (10, 20, 30)},
                            ranking=[{'original_feature': 'shared', 'importance': 1,
                                      'evidence': [{'model_feature': 'encoded_shared', 'importance': 1}]}],
                            unresolved=[])
            with patch('mepram.production.evaluate_targets.rank_originals', side_effect=ranking):
                result=features(index, mapping, audit, root/'features.json', False)
            candidates=json.loads((root/'candidate_features.json').read_text())
            metrics=json.loads((root/'candidate_metrics.json').read_text())
            self.assertEqual(len(candidates['models']), 4)
            self.assertEqual(candidates['unions']['10']['union_count'], 5)
            self.assertFalse(candidates['unions']['30']['provisional'])
            self.assertEqual(metrics['full_fitted_api_inputs']['count'], 5)
            self.assertEqual(metrics['models'][0]['ranking'][0]['evidence'][0]['model_feature'], 'encoded_shared')

    def test_report_rejects_stale_features(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); index=root/'index.json'; features=root/'features.json'
            index.write_text(json.dumps({'targets': []}))
            features.write_text(json.dumps({'selections_sha256': 'stale'}))
            with self.assertRaisesRegex(ValueError, 'stale'):
                evaluation_report(index, features, root/'report.md', False)
            features.write_text(json.dumps({'selections_sha256': digest(index), 'models': [], 'shared_top_features': {}}))
            evaluation_report(index, features, root/'report.md', False)
            self.assertTrue((root/'report.md').exists())
            evaluation_report(index, features, root/'report.md', False)


if __name__ == '__main__':
    unittest.main()
