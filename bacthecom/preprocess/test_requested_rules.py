"""Owner-requested consciousness, focus and previous-history rules."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
import pandas as pd
import yaml
from preprocess_merged_csv import consciousness_flag, infection_history_features, preprocess_csv

CONFIG_PATH = Path(__file__).parent / 'config/preprocess_bacthecom.yml'

class RequestedRulesTests(unittest.TestCase):
    def test_minimum_age_filter_is_applied_and_audited(self):
        cfg = yaml.safe_load(CONFIG_PATH.read_text())
        frame = pd.DataFrame({
            'hospital': ['vr'] * 4, 'record_id': ['1', '2', '3', '4'],
            'fecha_ingreso': ['2026-06-01'] * 4, 'fecha_hemocultivo': ['2026-06-01'] * 4,
            'edad': ['17', '18', '42', ''], 'mortalidad': ['0'] * 4,
            'fecha_mortalidad': [''] * 4,
        })
        with TemporaryDirectory() as tmp:
            source, output = Path(tmp) / 'input.csv', Path(tmp) / 'output.csv'
            frame.to_csv(source, index=False)
            _, full, filtered, audit = preprocess_csv(source, output, cfg, CONFIG_PATH)
        self.assertEqual(full.record_id.tolist(), ['2', '3'])
        self.assertEqual(filtered.record_id.tolist(), ['2', '3'])
        self.assertEqual(audit['age_filter']['minimum_age'], 18)
        self.assertEqual(audit['age_filter']['dropped_rows'], 2)
        self.assertEqual(audit['age_filter']['below_minimum_age_rows'], 1)
        self.assertEqual(audit['age_filter']['missing_or_invalid_age_rows'], 1)

    def test_consciousness_binary_and_complete(self):
        values = pd.Series(['Normal', ' NORMAL ', 'alerta y orientado', 'consciente',
                            'somnolencia', 'Estupor', 'COMA', 'somnoliento',
                            None, '', 0, 1, '0.0', '1.0', 'sin somnolencia'])
        self.assertEqual(consciousness_flag(values).tolist(), [0,0,0,0,1,1,1,1,0,0,0,1,0,1,0])

    def test_proxy_windows_boundaries_scope_and_actual_date_priority(self):
        cfg = yaml.safe_load(CONFIG_PATH.read_text())
        offsets = [1,30,31,90,91,0,-1,None,20,20,20]
        date = pd.Timestamp('2026-06-01')
        frame = pd.DataFrame({
            'hospital': ['ryc','vh','ryc','vh','ryc','vh','ryc','vh','vr','rs','ryc'],
            'fecha_hemocultivo': ['2026-06-01'] * len(offsets),
            'fecha_inicio_antib_previo_27': [(date-pd.Timedelta(days=d)).isoformat() if d is not None else None for d in offsets],
            'fecha_fin_antib_previo_27': [(date-pd.Timedelta(days=d)).isoformat() if d is not None else None for d in offsets],
            'fecha_episodio_previo_1': [None]*10 + ['2026-02-01'],
        })
        result, audit = infection_history_features(frame, cfg['merged_csv'])
        self.assertEqual(result.prev_infec_30d_yes_no.fillna(-1).tolist(), [1,1,0,0,0,-1,-1,-1,-1,-1,0])
        self.assertEqual(result.prev_infec_90d_yes_no.fillna(-1).tolist(), [1,1,1,1,0,-1,-1,-1,-1,-1,0])
        self.assertEqual(result.prev_infec_30d_counts.fillna(-1).tolist(), [1,1,0,0,0,-1,-1,-1,-1,-1,0])
        self.assertEqual(audit['infection_date_proxy']['rows'], 5)

    def test_hospital_specific_proxy_dates_and_distinct_window_counts(self):
        cfg = yaml.safe_load(CONFIG_PATH.read_text())
        frame = pd.DataFrame({
            'hospital': ['ryc', 'vh', 'ryc'],
            'fecha_hemocultivo': ['2026-06-01'] * 3,
            'fecha_inicio_antib_previo_1': ['2026-05-01', '2026-05-30', '2026-05-30'],
            'fecha_fin_antib_previo_1': ['2026-05-31', '2026-05-01', '2026-05-31'],
            'fecha_inicio_antib_previo_2': ['2026-05-02', '2026-05-30', '2026-05-30'],
            'fecha_fin_antib_previo_2': ['2026-05-31', '2026-05-03', '2026-05-29'],
        })
        result, _ = infection_history_features(frame, cfg['merged_csv'])
        self.assertEqual(result.prev_infec_30d_counts.tolist(), [1, 1, 2])
        self.assertEqual(result.prev_infec_30d_yes_no.tolist(), [1, 1, 1])

    def test_exports_focus_consciousness_and_ryc_zero(self):
        cfg = yaml.safe_load(CONFIG_PATH.read_text())
        labels = cfg['merged_csv']['main_focus_categories'] + ['ORL','SNC','desconocido']
        frame = pd.DataFrame({
            'hospital': ['ryc'] * 7 + ['vh'], 'record_id': list(map(str,range(8))),
            'fecha_ingreso': ['2026-06-01']*8, 'fecha_hemocultivo': ['2026-06-01']*8,
            'mortalidad': ['0']*8, 'fecha_mortalidad': [None]*8,
            'foco': labels, 'somnolencia_estupor_coma': [None]*7 + ['coma'],
        })
        with TemporaryDirectory() as tmp:
            src, dest = Path(tmp)/'in.csv', Path(tmp)/'out.csv'
            frame.to_csv(src,index=False)
            _, full, filtered, audit = preprocess_csv(src,dest,cfg,CONFIG_PATH)
            for table in [full, filtered]:
                self.assertEqual(table.somnolencia_estupor_coma.astype(int).tolist(), [0]*7+[1])
                focus = [c for c in table if c.startswith('foco__') or c == 'foco_other']
                self.assertEqual(len(focus),6)
                self.assertEqual(table[focus].sum(axis=1).tolist(),[1]*7+[0])
                self.assertEqual(table.foco_other.tolist(),[0]*5+[1,1,0])
                prev = [c for c in table if c.startswith('prev_') and '_dias_desde_' not in c]
                self.assertTrue(table.loc[:6,prev].eq(0).all().all())
            self.assertTrue(pd.isna(filtered.loc[7,'prev_infec_30d_yes_no']))
            self.assertEqual(audit['ryc_no_previous_history']['rows'],7)

if __name__ == '__main__':
    unittest.main()
