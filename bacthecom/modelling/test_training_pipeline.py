"""Coverage for direct benchmark-to-training preparation and helpers."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from bacthecom.modelling.prepare_from_benchmark import make_config
from bacthecom.modelling import data, model_pipeline
from bacthecom.modelling.shap_values import _save_matrix, _unwrap_estimator

TARGET = 'mortalidad_30_dias'


def selected(target=TARGET, algorithm='logistic', rank=1):
    return {'name': f'all_{target}_{rank}', 'target': {'name': target, 'task_type': 'binary',
            'main_metric': 'average_precision'}, 'algorithm': algorithm, 'seed': 42,
            'hospital': 'all', 'selection': {'rank': rank},
            'data': {'input_csv': '/cohort.csv', 'hospital_column': 'hospital'},
            'feature_policy': {'name': 'logistic', 'impute_numeric': 'mean',
                               'categorical_handling': 'one_hot', 'scale': 'standard',
                               'max_feature_missing_fraction': .5},
            'feature_view': {'name': 'continuous', 'exclude_columns': ['hospital', 'threshold']},
            'feature_set': {'name': 'all', 'strategy': 'none'},
            'model_parameter_overrides': {'C': .5, 'solver': 'liblinear', 'max_iter': 100},
            'benchmark_config': {'targets': [{'name': TARGET}]}}


def handoff():
    return {'kind': 'bacthecom_benchmark_training_handoff', 'schema_version': 1,
            'source_run': '/benchmark', 'runs': [selected()]}


class TrainingPipelineTests(unittest.TestCase):
    def test_shap_helpers_unwrap_and_write_matrix(self):
        class Wrapper:
            model_ = object()

        self.assertIs(_unwrap_estimator(Wrapper()), Wrapper.model_)
        estimator = object()
        self.assertIs(_unwrap_estimator(estimator), estimator)

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'shap_matrix.csv'
            _save_matrix(
                path,
                {'output': np.array([[1.0, -2.0], [3.0, 4.0]])},
                ['age', 'score'],
                pd.Index([10, 11]),
                np.array([0, 1]),
            )
            matrix = pd.read_csv(path)
            self.assertEqual(list(matrix.columns), ['row_index', 'target', 'age', 'score'])
            self.assertEqual(matrix.shape, (2, 4))

    def test_benchmark_handoff_defaults(self):
        cfg = make_config(handoff(), ['patient'])
        self.assertEqual(cfg['perform_rfecv'], 'nested')
        self.assertEqual(cfg['group_columns'], ['patient'])
        self.assertEqual(cfg['training']['n_trials'], 250)
        self.assertEqual([run['benchmark']['training_variant'] for run in cfg['runs']],
                         ['uncalibrated', 'calibrated'])
        self.assertEqual(cfg['runs'][0]['mode'], 'TARGET')
        self.assertEqual(cfg['runs'][0]['benchmark']['feature_policy']['max_feature_missing_fraction'], .5)
        self.assertEqual(cfg['runs'][0]['benchmark']['feature_policy']['impute_numeric'], 'mean')
        self.assertFalse(cfg['runs'][0]['benchmark']['feature_policy']['calibration']['enabled'])
        self.assertTrue(cfg['runs'][1]['benchmark']['feature_policy']['calibration']['enabled'])

    def test_benchmark_handoff_can_disable_rfecv(self):
        payload = handoff()
        payload['perform_rfecv'] = False
        cfg = make_config(payload, ['patient'])
        self.assertFalse(cfg['perform_rfecv'])

    def test_benchmark_handoff_supports_grouped_rfecv(self):
        payload = handoff()
        payload['perform_rfecv'] = 'grouped'
        cfg = make_config(payload, ['patient'])
        self.assertEqual(cfg['perform_rfecv'], 'grouped')

    def test_pooled_cohort_keeps_hospital_list(self):
        payload = handoff()
        payload['cohort_hospitals'] = ['VR', 'VH', 'RS', 'RYC']
        cfg = make_config(payload, ['patient'])
        for run in cfg['runs']:
            self.assertEqual(run['benchmark']['hospital'], payload['cohort_hospitals'])
            self.assertEqual(run['benchmark']['data']['hospital_filter'], payload['cohort_hospitals'])

        frame = pd.DataFrame({'hospital': ['VR', 'VH', 'RS', 'RYC', 'OTHER']})
        filtered, _, _ = data.filter_population(
            frame, frame, pd.Series(range(len(frame))), cfg['runs'][0]
        )
        self.assertEqual(list(filtered.index), [0, 1, 2, 3])

    def test_imported_preprocessing_and_native_catboost(self):
        X = pd.DataFrame({'a': [1., 2., np.nan, 8., 3., 5.], 'b': ['a', 'b']*3,
                          'mostly_missing': [1., np.nan, np.nan, np.nan, np.nan, np.nan]})
        y = pd.Series([0, 1]*3)
        for algorithm in ('logistic', 'catboost', 'random_forest', 'lightgbm', 'xgboost'):
            s = selected(algorithm=algorithm)
            s['feature_policy']['categorical_handling'] = 'native' if algorithm == 'catboost' else 'one_hot'
            s['feature_policy']['scale'] = 'none'
            run = {'benchmark': s, 'algorithm': algorithm, 'seed': 42}
            params = {'iterations': 3, 'n_estimators': 3, 'depth': 2, 'max_depth': 2, 'verbosity': -1}
            pipeline = model_pipeline.build_pipeline(
                X, run, {'training': {'n_cpus': 1}}, list(X), params, y
            ).fit(X, y)
            self.assertEqual(pipeline.predict_proba(X).shape, (6, 2))
            self.assertNotIn('mostly_missing', pipeline['preprocess'].get_feature_names_out())

    def test_patient_identifiers_preserve_leading_zeros(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'cohort.csv'
            path.write_text('patient,mortalidad_30_dias\n001,0\n1,1\n001,0\n')
            cfg = {'data': str(path), 'group_columns': ['patient'],
                   'runs': [{'target': TARGET, 'benchmark': {'target': {'task_type': 'binary'}}}]}
            _, _, groups = data.load_dataset(cfg)
            self.assertEqual(groups.nunique(), 2)
            self.assertEqual(groups.iloc[0], groups.iloc[2])
            self.assertNotEqual(groups.iloc[0], groups.iloc[1])

    def test_hospital_and_patient_filter_validation(self):
        frame = pd.DataFrame({'hospital': ['RS', 'VH'], 'a': [1, 2]})
        run = {'benchmark': selected()}
        run['benchmark']['hospital'] = 'VH'
        filtered, X, groups = data.filter_population(frame, frame, pd.Series([0, 1]), run)
        self.assertEqual(list(filtered.index), [1])
        settings = selected()
        settings['feature_policy']['calibration'] = {'enabled': True, 'method': 'sigmoid', 'cv': 3}
        model_pipeline.validate_settings(settings)

        centro_frame = pd.DataFrame({'centro': ['HURS', 'HUVR'], 'a': [1, 2]})
        centro_run = {'benchmark': selected()}
        centro_run['benchmark']['hospital'] = 'HURS'
        centro_run['benchmark']['data'] = {'centro_column': 'centro'}
        filtered, _, _ = data.filter_population(
            centro_frame, centro_frame, pd.Series([0, 1]), centro_run
        )
        self.assertEqual(list(filtered.index), [0])


if __name__ == '__main__':
    unittest.main()
