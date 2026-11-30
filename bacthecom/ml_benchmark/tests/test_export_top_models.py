"""Training handoff preserves actual settings and validation-only selection."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from ml_benchmark.export_top_models import export


class ExportTests(unittest.TestCase):
    def test_handoff_selection_and_overrides(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            run = root / '03-ML_BENCHMARK/run'
            reports = run / 'results/reports'
            reports.mkdir(parents=True)
            config = {'data': {'input_csv': '/original.csv'},
                      'split': {'random_state': 17},
                      'feature_policies': {'tree': {'impute_numeric': 'median'}}}
            (run / 'benchmark.yml').write_text(yaml.safe_dump(config))
            matrix, rankings = [], []
            for i in range(6):
                name = f'job_{i}'
                matrix.append(dict(global_index=i, combination_name=name, config='benchmark.yml',
                                   input_csv='/cohort.csv', hospital='all', model='random_forest',
                                   imputation_method='knn', drop50='yes', oversampling='none' if i < 5 else 'smotenc'))
                directory = run / 'results/jobs' / name
                directory.mkdir(parents=True)
                (directory / 'summary.json').write_text(json.dumps({
                    'status': 'completed', 'target': {'name': 'mortalidad_14_dias'},
                    'model': 'random_forest', 'feature_view': {'name': 'continuous'},
                    'feature_set': {'strategy': 'none'},
                    'feature_policy': {'impute_numeric': 'knn', 'max_feature_missing_fraction': .5},
                    'tuning': {'best_params': {'max_depth': 3}}}))
                rankings.append(dict(global_index=i, combination_name=name, hospital='all',
                                     target='mortalidad_14_dias', target_mode='direct', status='completed',
                                     settings_status='mismatch' if i == 0 else 'matched',
                                     validation_rank=i, validation_main_metric=.9-i*.1,
                                     oversampling='none' if i < 5 else 'smotenc',
                                     main_metric='average_precision', summary_path=str(directory/'summary.json'),
                                     test_main_metric=i*.1))
            pd.DataFrame(matrix).to_csv(run/'job_matrix.csv', index=False)
            path = reports/'model_rankings.csv'
            pd.DataFrame(rankings).to_csv(path, index=False)
            output = export(run)
            self.assertEqual(output.parent, root/'04-TRAINING')
            runs = json.loads((output/'selected_runs.json').read_text())['runs']
            self.assertEqual([r['name'] for r in runs], ['job_1', 'job_2', 'job_3', 'job_5'])
            self.assertEqual([r['oversampling'] for r in runs], ['none', 'none', 'none', 'smotenc'])
            self.assertEqual(runs[0]['seed'], 17)
            self.assertEqual(runs[0]['model_parameter_overrides'], {'max_depth': 3})
            self.assertEqual(runs[0]['benchmark_config']['feature_policies']['tree']['impute_numeric'], 'knn')
            self.assertEqual(runs[0]['data']['input_csv'], '/cohort.csv')
            self.assertNotEqual(export(run), output)  # never overwrite prior exports
            rankings = pd.DataFrame(rankings)
            rankings['settings_status'] = 'mismatch'
            rankings.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, 'No completed'):
                export(run)


if __name__ == '__main__':
    unittest.main()
