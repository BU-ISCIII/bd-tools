import unittest
import pandas as pd
from bacthecom.episode_identity import add_episode_id, attach_episode_ids


class EpisodeIdentityTests(unittest.TestCase):
    def frame(self):
        return pd.DataFrame({'record_id': ['001', '001'], 'fecha_ingreso': ['2026-01-01'] * 2,
                             'fecha_hemocultivo': ['2026-01-02', '2026-01-03'], 'hospital': [' vh ', 'VH']})

    def test_stable_unique_and_reorder(self):
        frame = self.frame()
        result = add_episode_id(frame)
        self.assertEqual(result.episode_id.iloc[0], '001|2026-01-01|2026-01-02|VH')
        self.assertEqual(result.episode_id.nunique(), 2)
        pd.testing.assert_series_equal(add_episode_id(frame.iloc[::-1]).episode_id.sort_index(), result.episode_id)
        pd.testing.assert_frame_equal(add_episode_id(result), result)
        other = frame.iloc[[0]].assign(hospital='RS')
        self.assertNotEqual(add_episode_id(other).episode_id.iloc[0], result.episode_id.iloc[0])

    def test_invalid_duplicate_and_stale(self):
        for bad in (self.frame().assign(fecha_hemocultivo='2026-01-02'),
                    self.frame().assign(record_id=None), self.frame().assign(fecha_ingreso='bad'),
                    self.frame().assign(episode_id='stale')):
            with self.assertRaises(ValueError):
                add_episode_id(bad)
        self.assertEqual(add_episode_id(self.frame().assign(episode_id='old'), overwrite=True).episode_id.nunique(), 2)

    def test_escaping_and_prediction_alignment(self):
        frame = add_episode_id(self.frame().assign(record_id=['a|b', 'a%7Cb']))
        self.assertTrue(frame.episode_id.iloc[0].startswith('a%7Cb|'))
        self.assertTrue(frame.episode_id.iloc[1].startswith('a%257Cb|'))
        predictions = attach_episode_ids(pd.DataFrame({'row_index': [1, 0, 1]}), frame)
        self.assertEqual(predictions.episode_id.tolist(), frame.episode_id.iloc[[1, 0, 1]].tolist())
        with self.assertRaises(ValueError):
            attach_episode_ids(pd.DataFrame({'row_index': [9]}), frame)

    def test_benchmark_excludes_identity_and_keeps_alignment(self):
        import tempfile
        from pathlib import Path
        from bacthecom.ml_benchmark.config import load_config
        from bacthecom.ml_benchmark.jobs import build_job_matrix
        from bacthecom.ml_benchmark.runner import _prepare_job_data
        config_path = Path(__file__).parent/'ml_benchmark/config/test_benchmark.yml'
        config = load_config(config_path)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'cohort.csv'
            frame = self.frame().assign(example_outcome=[0, 1], age=[40, 60])
            frame.to_csv(path, index=False)
            config.raw['data']['input_csv'] = str(path)
            prepared = _prepare_job_data(config, build_job_matrix(config)[0])
            self.assertNotIn('episode_id', prepared['X'])
            self.assertNotIn('record_id', prepared['X'])
            expected = add_episode_id(frame).episode_id
            pd.testing.assert_series_equal(prepared['episode_identifiers'].episode_id, expected)
