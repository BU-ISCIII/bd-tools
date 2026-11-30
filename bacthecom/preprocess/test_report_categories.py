"""Clinical grouping and plot checks using synthetic data."""
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use('Agg')
import pandas as pd

from preprocess_report import (
    DEFAULT_COLORS, feature_categories, feature_type, grouped_slide_missingness, load_report_config,
    write_category_missingness_panels, write_grouped_missingness_chart_png,
    write_missingness_chart_png, write_variable_distribution_chart_png,
    variable_distribution_filtered_vs_unfiltered,
)
from build_summary_excel_file import build_rows, HEADERS


class ReportCategoryTests(unittest.TestCase):
    def setUp(self):
        self.config = load_report_config(Path(__file__).parent / 'config/preprocess_bacthecom_report.yml')

    def test_specific_histories_precede_current_microbiology(self):
        names = ['prev_infec_Escherichia_coli', 'prev_resist_BLEE', 'prev_infec_num_slots',
                 'resistant_prev_BLEE', 'prev_antib_Penicilinas', 'resistant_otros_BLEE',
                 'infec_Ecoli', 'foco__urinario', 'taquicardia', 'diabetes', 'mortalidad_any', 'new_unknown']
        groups = feature_categories(names, self.config['feature_categories'], [], {})
        self.assertEqual([groups[n] for n in names[:4]], ['Previous infections'] * 4)
        self.assertEqual(groups['prev_antib_Penicilinas'], 'Previous antibiotics')
        self.assertEqual(groups['resistant_otros_BLEE'], 'Other cultures')
        self.assertEqual(groups['infec_Ecoli'], 'Current microbiology')
        self.assertEqual(groups['foco__urinario'], 'Focus and severity')
        self.assertEqual(groups['taquicardia'], 'Symptoms and signs')
        self.assertEqual(groups['diabetes'], 'Comorbidities')
        self.assertEqual(groups['mortalidad_any'], 'Outcomes and post-episode information')
        self.assertEqual(groups['new_unknown'], 'Unmapped')

    def test_history_summaries_have_report_categories(self):
        expected = {
            'prev_antib_yes_no': 'Previous antibiotics',
            'prev_antib_num_exposiciones': 'Previous antibiotics',
            'prev_antib_dias_desde_ultimo': 'Previous antibiotics',
            'prev_infec_yes_no': 'Previous infections',
            'prev_infec_num_slots': 'Previous infections',
            'prev_infec_dias_desde_ultima': 'Previous infections',
            'prev_hospit_30d': 'Healthcare exposure',
        }
        actual = feature_categories(list(expected), self.config['feature_categories'], [], {})
        self.assertEqual(actual, expected)

    def test_feature_types_use_schema_before_observed_values(self):
        schema = {
            'identifier_columns': ['record_id'], 'target_columns': ['mortalidad_any', 'mortalidad_14_dias'],
            'config': {'merged_csv': {'nonnegative_columns': ['edad'], 'categorical_columns': ['foco']}},
            'engineered_feature_definitions': {'prev_resist_BLEE': {}},
        }
        cases = {
            'record_id': ([1, 2], 'identifier'), 'fecha_ingreso': (['2026-01-01'], 'datetime'),
            'edad': ([0, 1], 'continuous'), 'foco': (['urinario'], 'categorical'),
            'foco__urinario': ([None], 'binary'), 'prev_resist_BLEE': ([None], 'binary'),
            'prev_infec_num_slots': ([0, 1], 'discrete'), 'mortalidad_any': ([None], 'binary'),
            'prev_infec_30d_counts': ([None], 'discrete'), 'prev_infec_30d_yes_no': ([None], 'binary'),
            'mortalidad_14_dias': ([None], 'binary'), 'diabetes': ([0, 1], 'binary'), 'unavailable': ([None], 'unknown'),
        }
        for column, (values, expected) in cases.items():
            self.assertEqual(feature_type(column, pd.Series(values), schema), expected, column)

    def test_bands_partition_features_and_plot_exports(self):
        frame = pd.DataFrame({'edad': [1, 2], 'sexo': [0, None], 'diabetes': [None, None]})
        groups = feature_categories(list(frame), self.config['feature_categories'], [], {})
        labels = list(dict.fromkeys(groups.values()))
        logs = [{'table_name': label, 'output_columns': [c for c in frame if groups[c] == label]} for label in labels]
        domains = {label: label for label in labels}
        bands = grouped_slide_missingness(frame, logs, domains, labels)
        self.assertEqual(bands['variables'].sum(), 3)
        self.assertEqual(bands[['0%', '>0-10%', '10-40%', '40-80%', '80-100%']].sum().sum(), 3)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_missingness_chart_png(frame, output_path=root/'missing.png', colors=DEFAULT_COLORS)
            write_grouped_missingness_chart_png(frame, detailed_logs=logs, output_path=root/'grouped.png', domain_by_stage=domains, variable_group_labels=labels)
            write_category_missingness_panels(frame, groups, labels, root/'panels.png')
            distribution = variable_distribution_filtered_vs_unfiltered(full_df=frame[['edad']], filtered_df=frame,
                detailed_logs=logs, domain_by_stage=domains, variable_group_labels=labels)
            self.assertEqual(distribution.filtered_variables.sum(), 3)
            write_variable_distribution_chart_png(distribution, output_path=root/'counts.png', colors=DEFAULT_COLORS)
            for name in ['missing', 'grouped', 'panels', 'counts']:
                for extension in ['png', 'svg']:
                    self.assertGreater((root/f'{name}.{extension}').stat().st_size, 100)
            frame.to_csv(root/'full.csv', index=False)
            frame.to_csv(root/'filtered.csv', index=False)
            (root/'logs.json').write_text(json.dumps([]))
            rows = build_rows(full_dataset_path=root/'full.csv', filtered_dataset_path=root/'filtered.csv',
                              detailed_log_path=root/'logs.json', feature_domain_map=groups)
            self.assertEqual(rows[1][HEADERS.index('source domain')], 'Demographics')
            reused_rows = build_rows(full_dataset_path=root/'full.csv',
                filtered_dataset_path=root/'not_read.csv', detailed_log_path=root/'not_read.json',
                feature_domain_map=groups, detailed_logs=[], filtered_columns=list(frame))
            self.assertEqual(reused_rows, rows)



if __name__ == '__main__':
    unittest.main()
