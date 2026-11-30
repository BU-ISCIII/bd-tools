"""Regression checks for missingness, culture timing and pooled feature encoding."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import yaml

from preprocess_merged_csv import (
    antibiotic_features, load_domain_config, infection_history_features, clinical_features,
    evidence_flag, microbiology_features, preprocess_csv, mortality_targets,
    episode_duration_targets, exclude_invalid_microorganisms,
    recency_features, admission_history_features,
)

CONFIG_PATH = Path(__file__).parent / 'config/preprocess_bacthecom.yml'


class FeatureEngineeringTests(unittest.TestCase):
    def setUp(self):
        self.config = yaml.safe_load(CONFIG_PATH.read_text())
        self.settings = self.config['merged_csv']

    def test_microbiology_trace_preserves_raw_values_and_hospital_source_rows(self):
        import json
        frame = pd.DataFrame({
            'hospital': ['rs', ' vr '], 'record_id': ['001', '002'],
            'fecha_ingreso': ['2026-01-01'] * 2,
            'fecha_hemocultivo': ['2026-01-10'] * 2,
            'mortalidad': ['0'] * 2, 'fecha_mortalidad': [''] * 2,
            'microorganismo': ['', ' Staphylococcus aureus MR '],
            'fenotipo_resistencia': ['', ' mr '],
            'microorganism_episodio_previo_1': ['', 'Escherichia coli; mystery organism'],
            'feno_resist_infec_prev_1': ['', 'BLEE; mystery phenotype'],
            'fecha_episodio_previo_1': ['', '2026-01-11'],
            'microorganismo_otros_cult_1': ['', ''],
            'fenotipo_resistencia_otros_1': ['', ''],
        })
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.csv', Path(directory) / 'output.csv'
            frame.to_csv(source, index=False)
            _, _, filtered, audit = preprocess_csv(source, output, self.config, CONFIG_PATH, hospital='vr')
            trace = pd.read_csv(output.with_name('output_microbiology_audit.csv'), keep_default_na=False)
            self.assertEqual(len(trace), 3)
            self.assertEqual(trace.source_row_number.tolist(), [1, 1, 1])
            self.assertEqual(trace.row_number.tolist(), [0, 0, 0])
            ids = pd.read_csv(output.with_name('output_identifiers.csv'))
            self.assertEqual(trace.episode_id.unique().tolist(), ids.episode_id.tolist())
            current = trace.loc[trace.context.eq('infec')].iloc[0]
            self.assertEqual(current.organism_raw, ' Staphylococcus aureus MR ')
            self.assertEqual(current.phenotype_raw, ' mr ')
            self.assertEqual(current.phenotype_cleaned, 'mr')
            self.assertEqual(current.phenotype_resolved, 'MRSA')
            self.assertTrue(current.phenotype_alias_applied)
            self.assertEqual(json.loads(current.organism_embedded_phenotypes), ['MRSA'])
            previous = trace.loc[trace.context.eq('prev_infec')].iloc[0]
            self.assertFalse(previous.eligible_by_timing)
            self.assertEqual(json.loads(previous.unmapped_organisms), ['mystery organism'])
            self.assertEqual(json.loads(previous.unmapped_phenotypes), ['mystery phenotype'])
            self.assertTrue(pd.isna(filtered.prev_infec_Escherichia_coli.iloc[0]))
            other = trace.loc[trace.context.eq('otros')].iloc[0]
            self.assertEqual(other.organism_raw, '')
            self.assertEqual(other.organism_evidence, '')
            saved = json.loads(output.with_name('output_audit.json').read_text())
            self.assertEqual(saved['microbiology_trace']['records'], 3)
            self.assertEqual(saved['microbiology_trace']['phenotype_alias_records'], 1)
            self.assertEqual(saved['microbiology_trace']['rules'], self.settings['microbiology'])

    def test_hospital_specific_laboratory_corrections_are_applied_and_audited(self):
        import json
        frame = pd.DataFrame({
            'hospital': ['ryc', 'ryc', 'vh', 'vh', 'vr'],
            'record_id': ['1', '2', '3', '4', '5'],
            'fecha_ingreso': ['2026-01-01'] * 5,
            'fecha_hemocultivo': ['2026-01-10'] * 5,
            'mortalidad': ['0'] * 5, 'fecha_mortalidad': [''] * 5,
            'linfocitos': ['15000', '1000', '20000', '500', '15000'],
            'proteina_c_reactiva': ['2', '3', '4', '5', '6'],
        })
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.csv', Path(directory) / 'output.csv'
            frame.to_csv(source, index=False)
            _, full, filtered, audit = preprocess_csv(source, output, self.config, CONFIG_PATH)
            self.assertTrue(pd.isna(full.loc[0, 'linfocitos']))
            self.assertEqual(full.loc[2, 'proteina_c_reactiva'], '40.0')
            self.assertTrue(pd.isna(filtered.loc[0, 'linfocitos']))
            self.assertEqual(filtered.loc[1, 'linfocitos'], 1000)
            self.assertEqual(filtered.loc[2, 'proteina_c_reactiva'], 40)
            self.assertEqual(filtered.loc[3, 'proteina_c_reactiva'], 50)
            self.assertEqual(filtered.loc[4, 'linfocitos'], 15000)
            self.assertEqual(filtered.loc[4, 'proteina_c_reactiva'], 6)
            rules = audit['hospital_specific_laboratory_corrections']['rules']
            self.assertEqual(rules[0]['changed_rows'], 1)
            self.assertEqual(rules[1]['changed_rows'], 2)
            saved = json.loads(output.with_name('output_audit.json').read_text())
            self.assertEqual(saved['hospital_specific_laboratory_corrections'], audit['hospital_specific_laboratory_corrections'])

    def test_history_export_names_and_unknown_focus(self):
        import json
        focus = [None, None, None, 'desconocido', 'urinario', 'unknown', 'no consta', 'respiratorio']
        frame = pd.DataFrame({
            'hospital': ['ryc'] * 8, 'record_id': [str(i) for i in range(8)],
            'fecha_ingreso': ['2026-01-01'] * 8, 'fecha_hemocultivo': ['2026-01-10'] * 8,
            'mortalidad': ['0'] * 8, 'fecha_mortalidad': [''] * 8,
            'neoplasia': ['1', '0', None, '1', '0', None, '1', '0'],
            'foco': focus, 'fiebre': ['1', '0', None, '0', '1', None, 'sí', '0'],
            'foco_desconocido': ['0', '1', '1', '0', '1', '0', '0', '1'],
            'microorganism_episodio_previo_1': ['E. coli BLEE'] * 8,
            'antimicrobiano_previo_1': ['Amoxicilina'] * 8,
        })
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.csv', Path(directory) / 'output.csv'
            frame.to_csv(source, index=False)
            _, full, filtered, audit = preprocess_csv(source, output, self.config, CONFIG_PATH)
            for table in [full, filtered]:
                self.assertEqual(table.cancer_yes_no.fillna(-1).tolist(), [1, 0, -1, 1, 0, -1, 1, 0])
                self.assertEqual(table.foco_desconocido.fillna(-1).tolist(), [1, -1, -1, 1, 0, 1, 1, 0])
                focus_columns = ['foco__urinario', 'foco_other']
                self.assertTrue(table.loc[[0, 3, 5, 6], focus_columns].eq(0).all().all())
                self.assertEqual(table.loc[4, focus_columns].tolist(), [1, 0])
                self.assertEqual(table.loc[7, focus_columns].tolist(), [0, 1])
                self.assertTrue(table.loc[[1, 2], focus_columns].isna().all().all())

                self.assertTrue(table.prev_infec_Escherichia_coli.eq(1).all())
                self.assertTrue(table.prev_resist_BLEE.eq(1).all())
                self.assertTrue(table.prev_resist_yes_no.eq(1).all())
                self.assertTrue(table.prev_antib_Penicilinas.eq(1).all())
                self.assertFalse(any(c.startswith(('infec_prev_', 'res_prev_', 'antib_prev_')) for c in table))
            schema = json.loads(output.with_name('output_schema.json').read_text())
            self.assertIn('prev_resist_yes_no', schema['engineered_feature_definitions'])
            expected_summaries = {
                'prev_antib_yes_no', 'prev_antib_num_exposiciones', 'prev_antib_num_familias',
                'prev_antib_30d_yes_no', 'prev_antib_90d_yes_no',
                'prev_infec_yes_no', 'prev_infec_num_slots',
                'prev_infec_30d_yes_no', 'prev_infec_90d_yes_no', 'prev_infec_30d_counts', 'prev_infec_90d_counts',
                'prev_hospit_30d', 'prev_hospit_90d',
            }
            for columns in [full.columns, filtered.columns, schema['predictor_columns']]:
                self.assertFalse(any('child_pugh' in c or c == 'prev_resist_Other' or (c.startswith('prev_antib_') and (c.endswith('_dias') or '_dias_desde_' in c)) for c in columns))
                self.assertTrue(expected_summaries.issubset(columns))
                self.assertFalse(any(c.startswith(('antib_previo_', 'infec_previa_', 'hospit_previa_')) for c in columns))
                self.assertFalse({'num_inf_previas', 'dias_desde_ultimo_antib', 'dias_desde_ultima_infec'} & set(columns))
            for name in ['prev_infec_num_slots', 'prev_antib_num_exposiciones',
                         'prev_antib_dias_desde_ultimo', 'prev_infec_dias_desde_ultima',
                         'prev_infec_30d_counts', 'prev_infec_90d_counts']:
                self.assertNotIn(name, audit['generated_binary_prevalence'])

            for table in [full, filtered]:
                self.assertNotIn('infec_positive_slots', table)
            self.assertNotIn('infec_positive_slots', schema['predictor_columns'])
            self.assertNotIn('infec_positive_slots', schema['engineered_feature_definitions'])
            self.assertNotIn('infec_positive_slots', audit['engineered_feature_counts'])
            self.assertIn('foco_desconocido', audit['generated_binary_prevalence'])
            self.assertEqual(audit['unknown_focus_from_fever_rows'], 2)
            self.assertIn('frec_cardiaca', audit['missing_clinical_source_columns'])

    def test_ryc_confirmed_unmatched_history_is_zero(self):
        frame = pd.DataFrame({
            'hospital': ['ryc', 'ryc', 'vh', 'ryc', 'ryc', 'ryc'],
            'record_id': [str(i) for i in range(6)],
            'fecha_ingreso': ['2026-01-01'] * 6, 'fecha_hemocultivo': ['2026-01-10'] * 6,
            'mortalidad': ['0'] * 6, 'fecha_mortalidad': [''] * 6,
            'treatment_history_matched': [0, 1, 0, None, 0, 0],
            'microorganism_episodio_previo_1': [None, None, None, None, 'E. coli BLEE', None],
            'antimicrobiano_previo_1': [None, None, None, None, None, 'Amoxicilina'],
            'fecha_inicio_antib_previo_1': [None, None, None, None, None, '2026-01-11'],
        })
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.csv', Path(directory) / 'output.csv'
            frame.to_csv(source, index=False)
            _, full, filtered, audit = preprocess_csv(source, output, self.config, CONFIG_PATH)
            for table in [full, filtered]:
                flags = [c for c in table if c.startswith('prev_antib_')
                         and not c.endswith('_dias') and '_dias_desde_' not in c]
                self.assertTrue(table.loc[0, flags].eq(0).all())
                self.assertTrue(table.loc[[0, 1, 3], [c for c in table if c.startswith('prev_') and '_dias_desde_' not in c]].eq(0).all().all())
                self.assertNotIn('prev_antib_mean_dias', table)
                self.assertNotIn('prev_resist_Other', table)
                self.assertTrue(table.loc[[2, 5], 'prev_resist_yes_no'].isna().all())
                self.assertEqual(table.loc[4, 'prev_infec_Escherichia_coli'], 1)
                self.assertEqual(table.loc[4, 'prev_resist_BLEE'], 1)
            self.assertNotIn('treatment_history_matched', filtered)
            self.assertEqual(audit['ryc_no_previous_history']['rows'], 3)
            self.assertIn('0.0', audit['engineered_feature_counts']['prev_resist_yes_no'])

    def test_resistance_zero_requires_eligible_microbiology_evidence(self):
        frame = pd.DataFrame({
            'fecha_hemocultivo': ['2026-01-10'] * 4,
            'microorganismo': ['E. coli', None, 'E. coli', None],
            'fenotipo_resistencia': [None, None, 'BLEE', 'CARB'],
            'microorganism_episodio_previo_1': ['E. coli', None, 'E. coli', 'E. coli'],
            'fecha_episodio_previo_1': [None, None, '2026-01-09', '2026-01-11'],
            'feno_resist_infec_prev_1': [None, None, 'BLEE', None],
        })
        full, _, audit = microbiology_features(frame, self.settings)
        for column in ['resistant_BLEE', 'prev_resist_BLEE']:
            self.assertEqual(full.loc[0, column], 0)
            self.assertTrue(pd.isna(full.loc[1, column]))
            self.assertEqual(full.loc[2, column], 1)
        self.assertTrue(pd.isna(full.loc[3, 'prev_resist_BLEE']))
        self.assertEqual(full.loc[3, 'resistant_CARB'], 1)
        self.assertEqual(full.loc[3, 'resistant_BLEE'], 0)

    def test_cancer_uses_real_neoplasia_columns_in_csv_and_sqlite(self):
        from preprocess_pipeline import preprocess_comorbilidad
        frame = pd.DataFrame({
            'hospital': ['ryc'] * 6, 'record_id': [str(i) for i in range(6)],
            'fecha_ingreso': ['2026-01-01'] * 6, 'fecha_hemocultivo': ['2026-01-10'] * 6,
            'mortalidad': ['0'] * 6, 'fecha_mortalidad': [''] * 6,
            'neoplasia_tratamiento_activo': ['true', '0', None, 'false', '0.0', '0'],
            'neoplasia_solida_metastasica': [None, '0.0', None, None, '1.0', '0'],
            'neoplasia_solida_no_metastasica': ['0', 'false', None, '0', '0', '1'],
            'has_cancer': [0] * 6, 'cancer_yes_no': [None] * 6,
        })
        expected = [1, 0, -1, -1, 1, 1]
        legacy = preprocess_comorbilidad({'comorbilidad': frame}, {}).df
        self.assertEqual(legacy.cancer_yes_no.fillna(-1).tolist(), expected)
        self.assertNotIn('has_cancer', legacy)
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.csv', Path(directory) / 'output.csv'
            frame.to_csv(source, index=False)
            # Even older snapshots must no longer use their single absent column rule.
            self.config['merged_csv']['clinical_features']['binary_rules']['cancer_yes_no'] = {'column': 'neoplasia', 'eq': 1}
            _, full, filtered, audit = preprocess_csv(source, output, self.config, CONFIG_PATH)
            for table in [full, filtered]:
                self.assertEqual(table.cancer_yes_no.fillna(-1).tolist(), expected)
                self.assertNotIn('has_cancer', table)
                self.assertEqual(list(table).count('cancer_yes_no'), 1)
            self.assertEqual(len(audit['cancer_feature']['source_columns']), 3)

    def test_huvh_charlson_is_restored_from_workbook_by_episode_dates(self):
        from preprocess_pipeline import restore_huvh_charlson_from_workbook

        admission = pd.DataFrame({
            'record_id': ['sqlite-huvh-1', 'sqlite-huvh-2', 'sqlite-other'],
            'fecha_ingreso': pd.to_datetime(['2024-01-01', '2024-02-01', '2024-03-01']),
            'fecha_hemocultivo': pd.to_datetime(['2024-01-03', '2024-02-03', '2024-03-03']),
            'fecha_alta': pd.to_datetime(['2024-01-10', '2024-02-10', '2024-03-10']),
        })
        symptoms = pd.DataFrame({
            'record_id': admission['record_id'],
            'fecha_ingreso': admission['fecha_ingreso'],
            'fecha_hemocultivo': admission['fecha_hemocultivo'],
            'centro': ['HUVH', 'HUVH', 'HUVR'],
            'indice_de_charlson': [np.nan, np.nan, np.nan],
        })
        workbook = pd.DataFrame({
            'fecha_ingreso': pd.to_datetime([
                '2024-01-01', '2024-02-01', '2024-02-01', '2024-03-01',
            ]),
            'fecha_hemocultivo': pd.to_datetime([
                '2024-01-03', '2024-02-03', '2024-02-03', '2024-03-03',
            ]),
            'fecha_alta': pd.to_datetime([
                '2024-01-10', '2024-02-10', '2024-02-10', '2024-03-10',
            ]),
            'indice_de_charlson': [4, 6, 7, 9],
        })

        with TemporaryDirectory() as directory:
            source = Path(directory) / 'huvh.xlsx'
            workbook.to_excel(source, sheet_name='Hoja1', index=False)
            tables = {'episodio_ingreso': admission, 'signos_sintomas': symptoms}
            audit = restore_huvh_charlson_from_workbook(
                tables,
                {'excel_fallbacks': {'huvh_charlson': {
                    'enabled': True, 'source_file': str(source), 'sheet': 'Hoja1',
                }}},
            )

        restored = tables['signos_sintomas']['indice_de_charlson'].tolist()
        self.assertEqual(restored[0], 4.0)
        self.assertTrue(pd.isna(restored[1:]).all())
        self.assertTrue(pd.isna(restored[2]))
        self.assertEqual(audit['matched_rows'], 1)
        self.assertEqual(audit['ambiguous_episode_keys'], 1)

    def test_invalid_clinical_rule_fails_instead_of_zero(self):
        self.settings['clinical_features']['binary_rules']['bad_rule'] = {'column': 'edad', 'greater_than': 40}
        with self.assertRaisesRegex(ValueError, 'Invalid clinical comparison rule for bad_rule'):
            clinical_features(pd.DataFrame({'edad': [50]}), self.settings)

    def test_run_metadata_tracks_current_preprocess_sources(self):
        from unittest.mock import patch
        from preprocess_pipeline import run_metadata
        with patch('preprocess_pipeline.git_output', return_value='') as git:
            run_metadata('test')
        args = [call.args[0] for call in git.call_args_list]
        self.assertIn(['hash-object', 'bacthecom/preprocess/preprocess_pipeline.py'], args)
        status = next(command for command in args if command[0] == 'status')
        self.assertIn('bacthecom/preprocess/preprocess_merged_csv.py', status)
        self.assertIn('bacthecom/preprocess/config/preprocess_bacthecom_report.yml', status)

    def test_hepatopathy_zero_fill_and_either_severity(self):
        frame = pd.DataFrame({
            'hospital': ['ryc'] * 5, 'record_id': [str(i) for i in range(5)],
            'fecha_ingreso': ['2026-01-01'] * 5, 'fecha_hemocultivo': ['2026-01-10'] * 5,
            'mortalidad': ['0'] * 5, 'fecha_mortalidad': [''] * 5,
            'hepatopatia_ligera': [None, '1', None, '0', 'true'],
            'hepatopatia_moderada_o_grave': [None, None, '1', '0', 'true'],
            'hepatopatia_yes_no': ['1', '0', '0', '1', '0'],
        })
        from preprocess_pipeline import preprocess_comorbilidad
        legacy = preprocess_comorbilidad({'comorbilidad': frame}, {}).df
        self.assertEqual(legacy.hepatopatia_yes_no.tolist(), [0, 1, 1, 0, 1])
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.csv', Path(directory) / 'output.csv'
            frame.to_csv(source, index=False)
            _, full, filtered, audit = preprocess_csv(source, output, self.config, CONFIG_PATH)
            for table in [full, filtered]:
                self.assertEqual(table.hepatopatia_yes_no.tolist(), [0, 1, 1, 0, 1])
                self.assertEqual(table.hepatopatia_ligera.tolist(), [0, 1, 0, 0, 1])
                self.assertEqual(table.hepatopatia_moderada_o_grave.tolist(), [0, 0, 1, 0, 1])
            self.assertIn('hepatopatia_yes_no', audit['generated_binary_prevalence'])

    def test_infection_windows_and_audit_only_recency_export(self):
        import json
        offsets = [1, 30, 31, 90, 91, None, 0, -1, 40, 20, None]
        index = pd.Timestamp('2026-06-01')
        n = len(offsets)
        frame = pd.DataFrame({
            'hospital': ['ryc'] * n, 'record_id': [str(i) for i in range(n)],
            'fecha_ingreso': ['2026-06-01'] * n, 'fecha_hemocultivo': ['2026-06-01'] * n,
            'mortalidad': ['0'] * n, 'fecha_mortalidad': [''] * n,
            'microorganism_episodio_previo_1': ['E. coli'] * (n - 1) + [None],
            'fecha_episodio_previo_1': [(index - pd.Timedelta(days=d)).strftime('%Y-%m-%d') if d is not None else None for d in offsets],
            'microorganism_episodio_previo_2': [None] * 8 + ['E. coli', 'E. coli', None],
            'fecha_episodio_previo_2': [None] * n,
        })
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.csv', Path(directory) / 'output.csv'
            frame.to_csv(source, index=False)
            _, full, filtered, audit = preprocess_csv(source, output, self.config, CONFIG_PATH)
            self.assertEqual(filtered.prev_infec_30d_yes_no.fillna(-1).tolist(), [1, 1, 0, 0, 0, -1, -1, -1, -1, 1, 0])
            self.assertEqual(filtered.prev_infec_90d_yes_no.fillna(-1).tolist(), [1, 1, 1, 1, 0, -1, -1, -1, 1, 1, 0])
            self.assertEqual(full.prev_infec_dias_desde_ultima.iloc[:5].tolist(), [1, 30, 31, 90, 91])
            self.assertNotIn('prev_infec_dias_desde_ultima', filtered)
            self.assertNotIn('prev_infec_dias_desde_ultima', pd.read_csv(output.with_name('output_filtered.csv'), nrows=0))
            schema = json.loads(output.with_name('output_schema.json').read_text())
            self.assertNotIn('prev_infec_dias_desde_ultima', schema['predictor_columns'])
            self.assertNotIn('prev_infec_dias_desde_ultima', schema['generated_predictor_columns'])
            self.assertIn('prev_infec_dias_desde_ultima', schema['audit_only_feature_columns'])

    def test_merge_hospital_column_is_accepted_as_cohort_identifier(self):
        frame = pd.DataFrame({'hospital': ['vh', 'ryc'], 'record_id': ['001', '001'],
            'fecha_ingreso': ['2026-01-01'] * 2, 'fecha_hemocultivo': ['2026-01-10'] * 2,
            'mortalidad': ['0'] * 2, 'fecha_mortalidad': [''] * 2})
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.csv', Path(directory) / 'output.csv'
            frame.to_csv(source, index=False)
            _, _, filtered, audit = preprocess_csv(source, output, self.config, CONFIG_PATH)
            self.assertEqual(filtered.columns[:4].tolist(),
                ['hospital', 'fecha_ingreso', 'record_id', 'fecha_hemocultivo'])
            self.assertEqual(filtered.hospital.tolist(), ['vh', 'ryc'])
            self.assertEqual(filtered.record_id.tolist(), ['001', '001'])
            self.assertEqual(audit['cohort_counts'], {'vh': 1, 'ryc': 1})
            ids = pd.read_csv(output.with_name('output_identifiers.csv'))
            self.assertEqual(ids.patient_group.tolist(), ['vh:001', 'ryc:001'])
            self.assertEqual(ids.episode_id.nunique(), 2)
            frame.rename(columns={'hospital': 'hospital_cohort'}).to_csv(source, index=False)
            _, _, legacy, _ = preprocess_csv(source, output, self.config, CONFIG_PATH)
            pd.testing.assert_frame_equal(legacy, filtered)
            frame.drop(columns='hospital').to_csv(source, index=False)
            with self.assertRaisesRegex(ValueError, 'Missing required CSV columns.*hospital'):
                preprocess_csv(source, output, self.config, CONFIG_PATH)

    def test_hospital_outputs_are_scoped_before_feature_engineering(self):
        from preprocess_pipeline import run_pipeline
        import json
        frame = pd.DataFrame({'hospital': ['vr', 'rs', 'ryc', 'vh'],
            'record_id': ['001'] * 4, 'fecha_ingreso': ['2026-01-01'] * 4,
            'fecha_hemocultivo': ['2026-01-10'] * 4, 'mortalidad': ['0'] * 4,
            'creatinina': ['1,2', '', '2', '3'],
            'fecha_mortalidad': [''] * 4, 'foco': ['urinario', 'respiratorio', 'otro', 'otro'],
            'resultado_antibiograma_infec_previa_r_1': ['Ampicilina', '', '', ''],
            'fecha_episodio_previo_1': ['2026-01-02', '', '', '']})
        with TemporaryDirectory() as directory:
            source = Path(directory) / 'input.csv'
            frame.to_csv(source, index=False)
            for scope in ['cohort', 'vr', 'rs', 'ryc', 'vh']:
                output = Path(directory) / scope / 'output.csv'
                run_pipeline(source, output, CONFIG_PATH, hospital=None if scope == 'cohort' else scope)
                filtered = pd.read_csv(output.with_name('output_filtered.csv'))
                expected = frame if scope == 'cohort' else frame.loc[frame.hospital.eq(scope)]
                self.assertEqual(filtered.hospital.tolist(), expected.hospital.tolist())
                audit = json.loads(output.with_name('output_audit.json').read_text())
                self.assertEqual(audit['processing_scope'], scope)
                self.assertEqual(audit['source_input_rows'], 4)
                self.assertEqual(audit['input_rows'], len(expected))
                self.assertEqual(audit['cohort_counts'], expected.hospital.value_counts().to_dict())
                for suffix in ['identifiers.csv', 'outcomes.csv']:
                    self.assertEqual(len(pd.read_csv(output.with_name('output_' + suffix))), len(expected))
                for suffix in ['schema.json', 'binary_prevalence.csv', 'log_summary.csv', 'log_detailed.json']:
                    self.assertTrue(output.with_name('output_' + suffix).stat().st_size)
                if scope == 'vr':
                    self.assertEqual(filtered.prev_resist_yes_no.tolist(), [1])
                    self.assertNotIn('foco__respiratorio', filtered)
                if scope == 'rs':
                    self.assertTrue(filtered.prev_resist_yes_no.isna().all())
                    self.assertTrue(filtered.creatinina.isna().all())
            frame.loc[frame.hospital.ne('vr')].to_csv(source, index=False)
            with self.assertRaisesRegex(ValueError, 'No input episodes for hospital: vr'):
                run_pipeline(source, Path(directory) / 'absent.csv', CONFIG_PATH, hospital='vr')
            self.assertFalse((Path(directory) / 'absent.csv').exists())
            with self.assertRaisesRegex(ValueError, 'requires merged CSV'):
                run_pipeline(Path('unused.sqlite'), config_path=CONFIG_PATH, hospital='vr')

    def test_domain_config_uses_run_settings(self):
        self.config['domain']['child_pugh_levels'] = ['a', 'unknown']
        self.assertEqual(load_domain_config(self.config)['child_pugh_levels'], ['a', 'unknown'])
        self.assertEqual(load_domain_config({})['child_pugh_levels'], ['a', 'b', 'c'])

    def test_eskape_and_other_are_multihot_in_all_contexts(self):
        self.settings['microbiology']['organism_patterns']['Enterococcus_faecium'] = r'(?:^|_)(?:enterococcus|e)_faecium(?:_|$)'
        organisms = ['E. coli', 'Klebsiella pneumoniae', 'Pseudomonas aeruginosa',
            'Staphylococcus aureus', 'Enterococcus faecium', 'Acinetobacter baumannii',
            'Enterobacter cloacae', 'Proteus mirabilis',
            'E. coli; Acinetobacter baumannii; Candida albicans', None, 'Negativo']
        frame = pd.DataFrame({'fecha_hemocultivo': ['2026-01-10'] * len(organisms),
            'microorganismo': organisms, 'microorganism_episodio_previo_1': organisms,
            'fecha_episodio_previo_1': ['2026-01-01'] * len(organisms)})
        full, _, _ = microbiology_features(frame, self.settings)
        labels = ['Ecoli', 'Kpneumoniae', 'Paeruginosa', 'Saureus',
                  'Enterococcus_faecium', 'Acinetobacter_baumannii', 'Enterobacter', 'Other']
        for context in ['infec', 'prev_infec']:
            context_labels = labels if context == 'infec' else [
                'Escherichia_coli', 'Klebsiella_pneumoniae', 'Pseudomonas_aeruginosa',
                'Staphylococcus_aureus', *labels[4:]]
            columns = [f'{context}_{label}' for label in context_labels]
            for index, label in enumerate(context_labels):
                self.assertEqual(full.loc[index, f'{context}_{label}'], 1)
                self.assertEqual(full.loc[index, columns].sum(), 1)
            self.assertEqual(full.loc[8, columns].sum(), 3)
            self.assertTrue(full.loc[9, columns].isna().all())
            self.assertTrue(full.loc[10, columns].eq(0).all())

    def test_hospital_organism_spelling_and_embedded_resistance(self):
        names = ['Staphylococcus aureus res. meticilina (SARM)',
                 'Staphylococcus aureus resistente a meticilina (SAR',
                 'Staohyloccus aureus res. meticilina (SARM)',
                 'Klebsiella pneumoniae BLEE y Carbapenemasa',
                 'Escherichia coli Cefamicinasa', 'Acinetobacter baumanii',
                 'Acinetobacter baumannii Multi-R', 'Pseudomonas aeruginosa multirresistente',
                 'Staphylococcus aureus sensible a meticilina',
                 'Escherichia coli BLEE negativo', 'Staphylococcus aureus',
                 'Escherichia coli sin BLEE', None]
        frame = pd.DataFrame({'fecha_hemocultivo': ['2026-01-10'] * len(names),
            'microorganismo': names, 'microorganism_episodio_previo_1': names,
            'fecha_episodio_previo_1': ['2026-01-01'] * len(names)})
        full, _, audit = microbiology_features(frame, self.settings)
        for prefix, mdr, any_resistance in [('resistant', 'multiresistant', 'resistant_any'),
                                             ('prev_resist', 'prev_resist_MDR', 'prev_resist_yes_no')]:
            self.assertTrue(full.loc[:2, f'{prefix}_MRSA'].eq(1).all())
            self.assertEqual(full.loc[3, f'{prefix}_BLEE'], 1)
            self.assertEqual(full.loc[3, f'{prefix}_CARB'], 1)
            self.assertEqual(full.loc[4, f'{prefix}_AMPC'], 1)
            self.assertTrue(full.loc[6:7, mdr].eq(1).all())
            self.assertTrue(full.loc[8:11, any_resistance].eq(0).all())
            self.assertTrue(pd.isna(full.loc[12, any_resistance]))
        self.assertTrue(full.loc[:2, 'infec_Saureus'].eq(1).all())
        self.assertEqual(full.loc[5, 'infec_Acinetobacter_baumannii'], 1)
        self.assertEqual(full.loc[5, 'infec_Other'], 0)
        self.assertEqual(full.loc[5, 'resistant_any'], 0)
        self.assertIn(names[0], audit['organism_name_resistance_annotations']['infec'])
        # Historical annotations cannot leak from same-day/future cultures.
        frame['fecha_episodio_previo_1'] = '2026-01-11'
        full, _, _ = microbiology_features(frame, self.settings)
        self.assertTrue(full.prev_resist_yes_no.isna().all())
        # Explicit phenotype fields and embedded annotations contribute by OR.
        frame['fenotipo_resistencia'] = None
        frame.loc[3, 'fenotipo_resistencia'] = 'AMPC'
        full, _, _ = microbiology_features(frame, self.settings)
        self.assertTrue(full.loc[3, ['resistant_BLEE', 'resistant_CARB', 'resistant_AMPC']].eq(1).all())

    def test_combined_current_and_vr_history_labels_reach_filtered_csv(self):
        frame = pd.DataFrame({'hospital': ['ryc', 'vr', 'vr', 'vh'],
            'record_id': ['1', '2', '3', '4'], 'fecha_ingreso': ['2026-01-01'] * 4,
            'fecha_hemocultivo': ['2026-01-10'] * 4, 'mortalidad': ['0'] * 4,
            'fecha_mortalidad': [''] * 4,
            'microorganismo': ['Klebsiella pneumoniae BLEE y Carbapenemasa',
                              'Klebsiella pneumoniae CARB', 'Staphylococcus aureus MR', 'E. coli'],
            'fenotipo_resistencia': [None, None, None, 'BLEE,ERNC'],
            'microorganism_episodio_previo_1': [None, 'Klebsiella pneumoniae ssp pneumoniae', None, None],
            'feno_resist_infec_prev_1': [None, 'BLEE', None, None],
            'fecha_episodio_previo_1': [None, '2026-01-02', None, None],
            'microorganism_episodio_previo_2': [None, 'Staphylococcus aureus ssp aureus', None, None],
            'feno_resist_infec_prev_2': [None, 'MRSA', None, None],
            'fecha_episodio_previo_2': [None, '2026-01-03', None, None],
            'microorganism_episodio_previo_5': [None, 'Enterobacter cloacae ssp cloacae', None, None],
            'feno_resist_infec_prev_5': [None, 'CARB', None, None],
            'fecha_episodio_previo_5': [None, '2026-01-04', None, None],
            'feno_resist_infec_prev_4': [None, None, 'BLEE', None],
            'fecha_episodio_previo_4': [None, None, '2026-01-11', None]})
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.csv', Path(directory) / 'output.csv'
            frame.to_csv(source, index=False)
            _, _, _, audit = preprocess_csv(source, output, self.config, CONFIG_PATH)
            filtered = pd.read_csv(output.with_name('output_filtered.csv'))
            self.assertTrue(filtered.loc[0, ['infec_Kpneumoniae', 'resistant_BLEE', 'resistant_CARB']].eq(1).all())
            self.assertTrue(filtered.loc[0, ['prev_resist_BLEE', 'prev_resist_CARB']].isna().all())
            self.assertTrue(filtered.loc[1, ['prev_resist_BLEE', 'prev_resist_CARB', 'prev_resist_MRSA', 'prev_resist_yes_no',
                'prev_infec_Klebsiella_pneumoniae', 'prev_infec_Staphylococcus_aureus', 'prev_infec_Enterobacter']].eq(1).all())
            self.assertEqual(filtered.loc[1, 'resistant_CARB'], 1)
            self.assertEqual(filtered.loc[1, 'prev_infec_num_slots'], 3)
            self.assertTrue(pd.isna(filtered.loc[2, 'prev_resist_BLEE']))
            self.assertEqual(filtered.loc[2, 'resistant_MRSA'], 1)
            self.assertEqual(filtered.loc[2, 'multiresistant'], 0)
            self.assertEqual(filtered.loc[3, 'resistant_BLEE'], 1)
            self.assertEqual(filtered.loc[3, 'resistant_Other'], 1)
            self.assertIn('ERNC', audit['unmapped_phenotype_values'])
            self.assertNotIn('infec', audit['ambiguous_organism_resistance_annotations'])

    def test_vr_saureus_mr_alias_is_site_and_species_specific(self):
        names = ['Staphylococcus aureus MR', 'Staphylococcus aureus',
                 'Staphylococcus aureus MR', 'Pseudomonas aeruginosa MR',
                 'Staphylococcus aureus MR; Pseudomonas aeruginosa MR',
                 'Staphylococcus aureus MR']
        frame = pd.DataFrame({'hospital': ['vr', 'vr', 'vh', 'vr', 'vr', 'vr'],
            'fecha_hemocultivo': ['2026-01-10'] * 6, 'microorganismo': names,
            'fenotipo_resistencia': ['MR', 'MR', 'MR', 'MR', 'MR', 'MRSA'],
            'microorganism_episodio_previo_1': names,
            'feno_resist_infec_prev_1': ['MR', 'MR', 'MR', 'MR', 'MR', 'MRSA'],
            'fecha_episodio_previo_1': ['2026-01-01'] * 6})
        full, _, audit = microbiology_features(frame, self.settings)
        for prefix, mdr, any_resistance in [('resistant', 'multiresistant', 'resistant_any'),
                                             ('prev_resist', 'prev_resist_MDR', 'prev_resist_yes_no')]:
            self.assertEqual(full[f'{prefix}_MRSA'].tolist(), [1, 1, 0, 0, 1, 1])
            self.assertEqual(full[mdr].tolist(), [0, 0, 1, 1, 1, 0])
        self.assertTrue(audit['hospital_phenotype_aliases_applied']['prev_infec'])
        self.assertIn('Pseudomonas aeruginosa MR', audit['ambiguous_organism_resistance_annotations']['infec'])
        # Source values are retained for traceability.
        self.assertEqual(frame.loc[0, 'fenotipo_resistencia'], 'MR')

    def test_recency_states_and_window_boundaries(self):
        days = pd.Series([None, None, 30, 31, 90, 91, 100, 20], dtype=float)
        history = pd.Series([False, True, True, True, True, True, True, True])
        uncertain = pd.Series([False, True, False, False, False, False, True, True])
        result = recency_features(days, history, uncertain, 'history', [30, 90])
        self.assertEqual(result.columns.tolist(), ['history_30d', 'history_90d'])
        self.assertTrue(pd.isna(result.history_30d.iloc[0]))
        self.assertTrue(pd.isna(result.history_30d.iloc[1]))
        self.assertEqual(result.history_30d.iloc[2:6].tolist(), [1, 0, 0, 0])
        self.assertEqual(result.history_90d.iloc[2:6].tolist(), [1, 1, 1, 0])
        self.assertTrue(pd.isna(result.history_90d.iloc[6]))
        self.assertEqual(result.history_30d.iloc[7], 1)
        self.assertTrue(pd.isna(days.iloc[0]))  # no fabricated zero-day recency

    def test_admission_windows_do_not_invent_90_day_dates(self):
        frame = pd.DataFrame({'hospit_mes_previo': [1, 0, 0, None, 1],
                              'hospit_ano_previo': [1, 0, 1, 0, 0]})
        result, audit = admission_history_features(frame, self.settings)
        self.assertEqual(result.prev_hospit_30d.iloc[:4].tolist(), [1, 0, 0, 0])
        self.assertEqual(result.prev_hospit_90d.iloc[:2].tolist(), [1, 0])
        self.assertTrue(pd.isna(result.prev_hospit_90d.iloc[2]))
        self.assertEqual(result.prev_hospit_90d.iloc[3], 0)
        self.assertTrue(pd.isna(result.prev_hospit_30d.iloc[4]))
        self.assertEqual(audit['admission_history_flag_conflicts'], 1)

    def test_raw_missingness_is_preserved_without_indicator_columns(self):
        frame = pd.DataFrame({'hospital': ['test'] * 2, 'record_id': ['1', '2'],
            'fecha_ingreso': ['2026-01-01'] * 2, 'fecha_hemocultivo': ['2026-01-10'] * 2,
            'mortalidad': ['0', '0'], 'fecha_mortalidad': ['', ''],
            'hepatopatia_ligera': ['', '1'], 'hepatopatia_moderada_o_grave': ['', '0'],
            'paciente_residencia': ['', 'True'], 'creatinina': ['', '2'],
            'foco': ['', 'urinario'], 'puntaje_child_pugh': ['', 'A']})
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.csv', Path(directory) / 'output.csv'
            frame.to_csv(source, index=False)
            _, _, filtered, audit = preprocess_csv(source, output, self.config, CONFIG_PATH)
            for c in ['paciente_residencia', 'foco__urinario']:
                self.assertTrue(pd.isna(filtered.loc[0, c]), c)
            self.assertEqual(audit['missing_values_assumed_absent'], {'hepatopatia_ligera': 1, 'hepatopatia_moderada_o_grave': 1})
            self.assertEqual(filtered.hepatopatia_yes_no.tolist(), [0, 1])
            self.assertEqual(filtered.loc[1, 'foco__urinario'], 1)
            self.assertFalse(any('child_pugh' in c for c in filtered))
            self.assertFalse(any(token in c for c in filtered for token in ['__missing', '_unknown', '_desconocida', '_recorded', '_timing_unverified', '_sin_historia']))
            exported = pd.read_csv(output.with_name('output_filtered.csv'))
            self.assertTrue(pd.isna(exported.loc[0, 'foco__urinario']))
            self.assertEqual(filtered.loc[1, 'hepatopatia_ligera'], 1)
            self.assertEqual(filtered.loc[1, 'paciente_residencia'], 1)
            self.assertTrue(pd.isna(filtered.loc[0, 'creatinina']))
            for prefix in ['prev_infec', 'prev_antib']:
                suffix = '_30d_yes_no' if prefix == 'prev_infec' else '_30d'
                self.assertTrue(pd.isna(filtered.loc[0, prefix + suffix]))
            self.assertNotIn('prev_antib_dias_desde_ultimo', filtered)

    def test_unknown_and_entirely_missing_categories_stay_missing(self):
        frame = pd.DataFrame({'hospital': ['test'] * 3, 'record_id': ['1', '2', '3'],
            'fecha_ingreso': ['2026-01-01'] * 3, 'fecha_hemocultivo': ['2026-01-10'] * 3,
            'mortalidad': ['0'] * 3, 'fecha_mortalidad': [''] * 3,
            'foco': ['', 'unknown', 'desconocido'], 'puntaje_child_pugh': ['', 'A/B', 'C']})
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.csv', Path(directory) / 'output.csv'
            frame.to_csv(source, index=False)
            _, _, filtered, _ = preprocess_csv(source, output, self.config, CONFIG_PATH)
            focus = filtered[[c for c in filtered if c.startswith("foco__") or c == "foco_other"]]
            self.assertTrue(focus.loc[0].isna().all())
            self.assertTrue(focus.loc[[1, 2]].eq(0).all().all())
            self.assertFalse(any('child_pugh' in c for c in filtered))
            self.assertFalse(any(c.endswith(('__missing', '__unknown')) for c in filtered))

    def test_only_admission_mortality_targets_are_generated(self):
        from preprocess_pipeline import create_mortality_targets, export_dataset_outputs
        from preprocess_report import DEFAULT_REPORT_CONFIG
        expected = ['mortalidad_any', 'mortalidad_14_dias', 'mortalidad_30_dias']
        frame = pd.DataFrame({
            'mortalidad': [1] * 4,
            'fecha_ingreso': ['2026-01-01'] * 4,
            'fecha_hemocultivo': ['2026-01-10'] * 4,
            'fecha_mortalidad': ['2026-01-15', '2026-01-16', '2026-01-31', '2026-02-01'],
        })
        for window in (14, 30):
            frame[f'mortalidad_{window}_dias_' + 'desde_hemocultivo'] = 1
        frame['mortalidad_dias_' + 'desde_hemocultivo'] = 10
        frame['foco_prev_urinaria'] = 1
        frame['foco_prev_arbitrary'] = 'legacy'
        frame['prev_foco_urinaria'] = 1
        frame['prev_foco_arbitrary'] = 'legacy'
        targets = mortality_targets(frame, self.config)
        self.assertEqual(list(targets), expected)
        self.assertEqual(targets.mortalidad_14_dias.tolist(), [1, 0, 0, 0])
        self.assertEqual(targets.mortalidad_30_dias.tolist(), [1, 1, 1, 0])
        sqlite = create_mortality_targets(frame, self.config)
        self.assertFalse(any(c.endswith('desde_hemocultivo') for c in sqlite))
        pd.testing.assert_frame_equal(sqlite[expected].astype(float), targets.astype(float))
        # Export also handles legacy fields and missing flags introduced by joins.
        legacy = sqlite.copy()
        legacy['mortalidad_dias_' + 'desde_hemocultivo'] = 10
        legacy['hepatopatia_ligera'] = [np.nan, np.nan, 1., 0.]
        with TemporaryDirectory() as directory:
            filtered, _, _ = export_dataset_outputs(legacy, Path(directory) / 'output.csv', self.config)
            self.assertFalse(any(c.endswith('desde_hemocultivo') for c in filtered))
            self.assertTrue(filtered.hepatopatia_ligera.iloc[:2].isna().all())
            self.assertEqual(filtered.hepatopatia_ligera.iloc[2:].tolist(), [1., 0.])
        report = yaml.safe_load((CONFIG_PATH.parent / 'preprocess_bacthecom_report.yml').read_text())
        report_expected = expected + ['duracion_episodio_ingreso', 'duracion_episodio_hemocultivo', 'duracion_hospitalizacion']
        for settings in (report, DEFAULT_REPORT_CONFIG):
            for key in ('predictive_targets', 'prediction_detail_sections'):
                self.assertEqual([entry['target_column'] for entry in settings[key]], report_expected)
            self.assertNotIn('desde_hemocultivo', str(settings))

    def test_episode_duration_targets_use_death_or_discharge_endpoint(self):
        frame = pd.DataFrame({
            'fecha_ingreso': ['2026-01-01', '2026-01-01', '2026-01-01'],
            'fecha_hemocultivo': ['2026-01-03', '2026-01-03', '2026-01-03'],
            'fecha_alta': ['2026-01-10', '2026-01-10', ''],
            'fecha_mortalidad': ['', '2026-01-07', ''],
            'duracion_hospitalizacion': ['9', '6', ''],
        })
        targets = episode_duration_targets(frame)
        self.assertEqual(targets.duracion_episodio_ingreso.iloc[:2].tolist(), [9.0, 6.0])
        self.assertEqual(targets.duracion_episodio_hemocultivo.iloc[:2].tolist(), [7.0, 4.0])
        self.assertEqual(targets.duracion_hospitalizacion.iloc[:2].tolist(), [9.0, 6.0])
        self.assertTrue(targets.iloc[2].isna().all())

        invalid = frame.copy()
        invalid.loc[0, 'fecha_alta'] = '2025-12-31'
        invalid_targets = episode_duration_targets(invalid)
        self.assertTrue(pd.isna(invalid_targets.loc[0, 'duracion_episodio_ingreso']))
        self.assertEqual(invalid_targets.loc[1, 'duracion_episodio_ingreso'], 6.0)

    def test_valid_microorganism_filter_rejects_unlisted_species(self):
        frame = pd.DataFrame({
            'microorganismo': ['Escherichia coli', 'Staphylococcus capitis', None, ''],
        })
        settings = {
            'microbiology': {
                'valid_microorganisms': ['Escherichia coli'],
                'valid_microorganisms_source': 'RAW/listado_bacterias.xlsx',
                'valid_microorganisms_source_column': 'Bacterias',
            }
        }
        excluded, audit = exclude_invalid_microorganisms(frame, settings)
        self.assertEqual(excluded.tolist(), [False, True, False, False])
        self.assertEqual(audit['excluded_rows'], 1)

    def test_mortality_accepts_mixed_numeric_and_boolean_values(self):
        flags = [False, True, ' FALSE ', 'tRuE', 0, 1, '0.0', '1.0', None, '']
        frame = pd.DataFrame({'mortalidad': flags, 'fecha_mortalidad': [None] * len(flags),
            'fecha_ingreso': ['2026-01-01'] * len(flags),
            'fecha_hemocultivo': ['2026-01-10'] * len(flags)})
        targets = mortality_targets(frame, self.config)
        self.assertEqual(targets.mortalidad_any.iloc[:8].tolist(), [0, 1, 0, 1, 0, 1, 0, 1])
        self.assertTrue(targets.mortalidad_any.iloc[8:].isna().all())
        self.assertEqual(targets.mortalidad_14_dias.iloc[0], 0)
        self.assertTrue(pd.isna(targets.mortalidad_14_dias.iloc[1]))
        frame.loc[0, 'fecha_mortalidad'] = '2026-01-11'
        self.assertEqual(mortality_targets(frame, self.config).mortalidad_any.iloc[0], 1)
        for invalid in ['tryue', 2, -1]:
            frame.loc[0, 'mortalidad'] = invalid
            with self.assertRaisesRegex(ValueError, 'unexpected values'):
                mortality_targets(frame, self.config)

    def test_boolean_csv_mortality_and_conflict_audit(self):
        frame = pd.DataFrame({'hospital': ['test'] * 3, 'record_id': ['1', '2', '3'],
            'fecha_ingreso': ['2026-01-01'] * 3, 'fecha_hemocultivo': ['2026-01-10'] * 3,
            'mortalidad': ['False', 'True', ''], 'fecha_mortalidad': ['2026-01-11', '', '']})
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'input.csv', Path(directory) / 'output.csv'
            frame.to_csv(source, index=False)
            _, _, filtered, audit = preprocess_csv(source, output, self.config, CONFIG_PATH)
            self.assertEqual(filtered.mortalidad_any.iloc[:2].tolist(), [1, 1])
            self.assertTrue(pd.isna(filtered.mortalidad_any.iloc[2]))
            self.assertEqual(audit['mortality_flag_date_conflicts'], 1)

    def test_missing_is_not_negative(self):
        result = evidence_flag(pd.Series([None, '', 'desconocido', 'No', 'Negativo', 'E. coli']))
        self.assertTrue(result.iloc[:3].isna().all())
        self.assertEqual(result.iloc[3:].tolist(), [0., 0., 1.])

    def test_history_uses_each_slots_date_before_aggregation(self):
        frame = pd.DataFrame({
            'fecha_hemocultivo': ['2026-01-10'] * 4,
            'microorganism_episodio_previo_1': ['E. coli'] * 4,
            'fecha_episodio_previo_1': ['2026-01-09', '2026-01-10', '2026-01-11', None],
            'feno_resist_infec_prev_1': ['BLEE'] * 4,
            'microorganismo_otros_cult_1': ['E. coli'] * 4,
            'fecha_ otros_cultivos_1': ['2026-01-09', '2026-01-10', '2026-01-11', None],
        })
        full, _, _ = microbiology_features(frame, self.settings)
        for column in ['prev_infec_Escherichia_coli', 'prev_resist_BLEE']:
            self.assertEqual(full[column].iloc[0], 1)
            self.assertTrue(full[column].iloc[1:3].isna().all())
            self.assertEqual(full[column].iloc[3], 1)
        self.assertEqual(full.otros_Ecoli.iloc[:2].tolist(), [1., 1.])
        self.assertTrue(full.otros_Ecoli.iloc[2:].isna().all())

    def test_multilabel_phenotypes_and_no_detection_is_zero(self):
        frame = pd.DataFrame({
            'fecha_hemocultivo': ['2026-01-10'] * 4,
            'fenotipo_resistencia': ['BLEE y Carbapenemasa', None, 'nuevo fenotipo', 'sin resistencia'],
            'resultado_antibiograma_hemocultivo_s': [None, 'Ampicilina', None, None],
        })
        full, predictors, audit = microbiology_features(frame, self.settings)
        self.assertEqual(full.loc[0, 'resistant_BLEE'], 1)
        self.assertEqual(full.loc[0, 'resistant_CARB'], 1)
        self.assertTrue(pd.isna(full.loc[1, 'resistant_any']))
        self.assertNotIn('antibiogram_recorded', full)
        self.assertTrue(pd.isna(full.loc[1, 'resistant_BLEE']))
        self.assertNotIn('phenotype_recorded', full)
        self.assertEqual(full.loc[2, 'resistant_Other'], 1)
        self.assertEqual(full.loc[3, 'resistant_any'], 0)
        self.assertEqual(audit['unmapped_phenotype_values'], ['nuevo fenotipo'])
        self.assertIn('resistant_any', predictors)
        self.assertNotIn('otros_Ecoli', predictors)
        conservative = dict(self.settings, microbiology=dict(self.settings['microbiology'], include_current_results=False))
        _, predictors, _ = microbiology_features(frame, conservative)
        self.assertNotIn('resistant_any', predictors)
        self.assertIn('prev_resist_yes_no', predictors)

    def test_five_slots_merge_and_future_records_do_not_leak(self):
        frame = pd.DataFrame({'fecha_hemocultivo': ['2026-01-10', '2026-01-10']})
        for slot in range(1, 6):
            frame[f'fecha_episodio_previo_{slot}'] = ['2026-01-01', '2026-01-11']
            frame[f'microorganism_episodio_previo_{slot}'] = [None, 'E. coli']
        frame['microorganism_episodio_previo_5'] = ['ESCHERICHIA COLI; Staphylococcus aureus; unknown species', 'E. coli']
        frame['feno_resist_infec_prev_5'] = ['CARB, MDR', 'CARB']
        full, _, _ = microbiology_features(frame, self.settings)
        for column in ['prev_infec_Escherichia_coli', 'prev_infec_Staphylococcus_aureus', 'prev_infec_Other', 'prev_resist_CARB', 'prev_resist_MDR']:
            self.assertEqual(full[column].iloc[0], 1)
            self.assertTrue(pd.isna(full[column].iloc[1]))
        self.assertEqual(full.prev_infec_positive_slots.iloc[0], 1)
        self.assertTrue(pd.isna(full.prev_infec_positive_slots.iloc[1]))
        self.assertNotIn('prev_infec_timing_unverified', full)
        self.assertFalse(any(name.startswith('fenotipo_dummy') for name in full))

    def test_resistance_only_slot_and_all_missing_history(self):
        frame = pd.DataFrame({
            'fecha_hemocultivo': ['2026-01-10', '2026-01-10'],
            'fecha_episodio_previo_5': ['2026-01-01', None],
            'feno_resist_infec_prev_5': ['BLEE', None],
        })
        full, _, _ = microbiology_features(frame, self.settings)
        self.assertEqual(full.prev_resist_BLEE.iloc[0], 1)
        self.assertTrue(pd.isna(full.prev_resist_BLEE.iloc[1]))
        self.assertNotIn('phenotype_prev_recorded', full)
        self.assertNotIn('prev_infec_recorded', full)
        self.assertTrue(full.prev_infec_Escherichia_coli.isna().all())

    def test_antibiotics_atc_only_unknown_future_duration_and_slot_27(self):
        frame = pd.DataFrame({
            'fecha_hemocultivo': ['2026-01-10'] * 5,
            'antimicrobiano_previo_1': ['amoxicilina', None, 'not_mapped', 'meropenem', None],
            'atc_antib_prev_1': [None, 'J01DH02', None, None, None],
            'fecha_inicio_antib_previo_1': ['2026-01-01', None, None, '2026-01-11', None],
            'fecha_fin_antib_previo_1': ['2026-01-09', None, None, '2026-01-12', None],
            'dias_trat_antimicrobiano_1': ['8', None, None, '1', None],
            'antimicrobiano_previo_27': ['ampicilina', None, None, None, None],
            'fecha_inicio_antib_previo_27': ['2026-01-02', None, None, None, None],
            'dias_trat_antimicrobiano_27': ['2', None, None, None, None],
        }, index=[4, 8, 9, 10, 11])
        result, audit = antibiotic_features(frame, self.settings, load_domain_config())
        groups = [f'prev_antib_{group}' for group in dict.fromkeys(self.settings['antibiotic_family_groups'].values())]
        self.assertEqual(len(groups), 12)
        self.assertFalse(result[groups].iloc[:3].isna().any().any())
        self.assertTrue(result[groups].iloc[3:].isna().all().all())
        self.assertEqual(result.prev_antib_Penicilinas.iloc[:3].tolist(), [1, 0, 0])
        self.assertEqual(result.prev_antib_Carbapenemas.iloc[:3].tolist(), [0, 1, 0])
        self.assertEqual(result.prev_antib_Otros_no_clasificados.iloc[:3].tolist(), [0, 0, 1])
        self.assertEqual(result.prev_antib_num_exposiciones.tolist(), [2, 1, 1, 0, 0])
        self.assertEqual(result.loc[4, 'prev_antib_num_familias'], 1)
        self.assertEqual(audit['rows_with_unknown_antibiotic_family_mapping'], [9])
        # Post-index end/duration cannot reveal future course length.
        frame.loc[4, 'fecha_fin_antib_previo_1'] = '2026-02-01'
        result, _ = antibiotic_features(frame, self.settings, load_domain_config())

    def test_source_only_and_resistance_only_history_count_recency(self):
        frame = pd.DataFrame({'fecha_hemocultivo': ['2026-01-10'] * 3,
            'especimen_previo_1': ['Orina', 'unknown specimen', None],
            'fecha_episodio_previo_1': ['2026-01-01', 'invalid', None],
            'feno_resist_infec_prev_5': ['BLEE', None, None],
            'fecha_episodio_previo_5': ['2026-01-09', None, None]})
        result, audit = infection_history_features(frame, self.settings)
        self.assertEqual(result.prev_infec_num_slots.tolist(), [2, 1, 0])
        self.assertFalse(any(c.startswith(('prev_foco_', 'foco_prev_')) for c in result))
        self.assertEqual(result.prev_infec_dias_desde_ultima.iloc[0], 1)
        self.assertEqual(audit['rows_with_unclassified_previous_infection'], [])

    def test_clinical_boundaries_missingness_and_devices(self):
        frame = pd.DataFrame({'frec_cardiaca': [100, 101, None],
            'frecuencia_respiratoria': [21, 22, None], 'tension_arterial_sist': [101, 100, None],
            'saturacion_po2': [90, 89, None], 'temperatura': [36, 39, None], 'neoplasia': [0, 1, None]})
        for col in self.settings['clinical_features']['device_columns']:
            frame[col] = [0, 1, None]
        result = clinical_features(frame, self.settings)
        for col in result.columns.drop('carga_dispositivos'):
            self.assertEqual(result[col].iloc[:2].tolist(), [0., 1.])
            self.assertTrue(pd.isna(result[col].iloc[2]))
        self.assertEqual(result.carga_dispositivos.iloc[:2].tolist(), [0., 6.])
        self.assertTrue(pd.isna(result.carga_dispositivos.iloc[2]))

    def test_csv_exports_numeric_engineered_features_without_drug_slots(self):
        frame = pd.DataFrame({
            'hospital': ['test'], 'record_id': ['001'],
            'fecha_ingreso': ['2026-01-01'], 'fecha_hemocultivo': ['2026-01-10'],
            'mortalidad': ['0'], 'fecha_mortalidad': [''],
            'microorganismo': ['E. coli'], 'fenotipo_resistencia': ['BLEE'],
            'barthel_inf_90': ['1'],
            'via_administ_antib_prev_27': ['IV'], 'dias_trat_antimicrobiano_27': ['5'],
            'duracion_uci': ['10'], 'control_foco': ['si'],
            'microorganism_episodio_previo_1': ['E. coli'],
            'fecha_episodio_previo_1': ['2025-12-01'], 'feno_resist_infec_prev_1': ['BLEE'],
        })
        for window in (14, 30):
            frame[f'mortalidad_{window}_dias_' + 'desde_hemocultivo'] = 1
        frame['mortalidad_dias_' + 'desde_hemocultivo'] = 10
        frame['foco_prev_urinaria'] = 1
        frame['foco_prev_arbitrary'] = 'legacy'
        frame['prev_foco_urinaria'] = 1
        frame['prev_foco_arbitrary'] = 'legacy'
        with TemporaryDirectory() as directory:
            source, output = Path(directory) / 'source.csv', Path(directory) / 'output.csv'
            frame.to_csv(source, index=False)
            _, full, filtered, audit = preprocess_csv(source, output, self.config, CONFIG_PATH)
            self.assertEqual(filtered.loc[0, 'prev_resist_yes_no'], 1)
            self.assertEqual(filtered.loc[0, 'resistant_BLEE'], 1)
            self.assertEqual(filtered.loc[0, 'infec_Ecoli'], 1)
            self.assertNotIn('otros_Ecoli', filtered)
            for table in [full, filtered]:
                self.assertFalse(any(c.startswith(('prev_foco_', 'foco_prev_')) for c in table))
            for path in [output, output.with_name('output_filtered.csv')]:
                self.assertFalse(any(c.startswith(('prev_foco_', 'foco_prev_')) for c in pd.read_csv(path, nrows=0)))
            self.assertFalse(any('fuente' in c for c in filtered))
            self.assertEqual(filtered.loc[0, 'mortalidad_any'], 0)
            self.assertNotIn('microorganismo', filtered)
            self.assertEqual(filtered.loc[0, 'barthel_inf_90'], 1)
            for column in ['via_administ_antib_prev_27', 'dias_trat_antimicrobiano_27', 'duracion_uci', 'control_foco']:
                self.assertNotIn(column, filtered)
            identifier_columns = ['hospital', 'fecha_ingreso', 'record_id', 'fecha_hemocultivo', 'episode_id']
            self.assertEqual(filtered.columns[:5].tolist(), identifier_columns)
            pd.testing.assert_frame_equal(filtered[identifier_columns[:4]], frame[identifier_columns[:4]])
            exported_filtered = pd.read_csv(output.with_name('output_filtered.csv'), dtype=str)
            self.assertEqual(exported_filtered.columns[:5].tolist(), identifier_columns)
            pd.testing.assert_frame_equal(exported_filtered[identifier_columns[:4]], frame[identifier_columns[:4]])
            self.assertTrue(all(pd.api.types.is_numeric_dtype(dtype) for dtype in filtered.iloc[:, 5:].dtypes))
            self.assertTrue(output.with_name('output_schema.json').exists())
            self.assertEqual(len(full), 1)
            self.assertFalse(any(c.endswith('desde_hemocultivo') for c in full))
            for exported in Path(directory).glob('output*.csv'):
                self.assertFalse(any(c.endswith('desde_hemocultivo') for c in pd.read_csv(exported, nrows=0)))
            import json
            schema = json.loads(output.with_name('output_schema.json').read_text())
            self.assertEqual(schema['identifier_columns'], identifier_columns)
            self.assertEqual(filtered.columns.tolist(), identifier_columns + schema['predictor_columns'] + schema['target_columns'])
            self.assertEqual(schema['target_columns'], ['mortalidad_any', 'mortalidad_14_dias', 'mortalidad_30_dias'])
            ids = pd.read_csv(output.with_name('output_identifiers.csv'))
            self.assertEqual(ids.episode_id.nunique(), 1)
            self.assertIn('episode_id', schema['metadata_columns'])
            self.assertIn('fenotipo_resistencia', schema['outcome_columns'])
            self.assertFalse(set(schema['predictor_columns']) & set(schema['outcome_columns']))
            self.assertFalse(set(schema['predictor_columns']) & set(schema['metadata_columns']))
            self.assertGreater(audit['generated_feature_count'], 40)
            self.assertIn('prev_antib_Penicilinas', audit['generated_binary_prevalence'])
            # Turning off current-result availability excludes all current mapped features.
            self.config['merged_csv']['microbiology']['include_current_results'] = False
            _, _, second, _ = preprocess_csv(source, output, self.config, CONFIG_PATH)
            self.assertNotIn('resistant_BLEE', second)
            self.assertNotIn('infec_Ecoli', second)
            self.assertIn('prev_resist_BLEE', second)
            frame['episode_id'] = 'same'
            duplicate = pd.concat([frame, frame.assign(record_id='2')], ignore_index=True)
            duplicate.to_csv(source, index=False)
            _, _, rebuilt, _ = preprocess_csv(source, output, self.config, CONFIG_PATH)
            self.assertEqual(rebuilt.episode_id.nunique(), 2)  # stale upstream IDs are rebuilt from keys


if __name__ == '__main__':
    unittest.main()
