"""Original-variable budgets preserve encodings and composite dependencies."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from mepram.production.feature_map import build_map, select_groups


def test_one_hot_and_recoded_lineage():
    mapping = build_map([dict(input_columns=['cancer', 'liver', 'age'],
        transformed_variables=[dict(source=['cancer', 'liver'], target=['cancer_A', 'cancer_B', 'liver_A'], how='one-hot encode')],
        created_variables=[dict(source='age', target='age_recoded')])])
    assert mapping['transformed_to_original']['cancer_A'] == ['cancer']
    assert mapping['transformed_to_original']['liver_A'] == ['liver']
    assert mapping['transformed_to_original']['age_recoded'] == ['age']


def test_budget_counts_originals_and_keeps_all_encodings():
    mapping = {'a_0': ['a'], 'a_1': ['a'], 'b': ['b'], 'ab': ['a', 'b']}
    importance = [{'feature': f, 'mean_abs_shap': v} for f, v in zip(mapping, [4, 3, 5, 0])]
    columns, originals, ranking = select_groups(importance, mapping, 1)
    assert columns == ['a_0', 'a_1']
    assert originals == ['a']
    columns, originals, _ = select_groups(importance, mapping, 2)
    assert columns == list(mapping)
    assert originals == ['a', 'b']


def test_fitted_encoder_lineage_survives_sanitization():
    from types import SimpleNamespace
    from mepram.production.feature_map import resolve_model_map
    encoder = SimpleNamespace(categories_=[['x_y', 'z']], get_feature_names_out=lambda columns: ['cat_x_y', 'cat_z'])
    prep = SimpleNamespace(numeric_columns=['age'], categorical_columns=['cat'],
        kept_categorical_columns_=['cat'], one_hot_encoder_=encoder,
        feature_name_mapping_={'age': 'age', 'age_qcut': 'age_qcut', 'cat_x_y': 'safe0', 'cat_z': 'safe1', 'cat__missing': 'cat__missing'})
    result = resolve_model_map(prep, {'age': ['original_age'], 'cat': ['original_cat']})
    assert result['safe0'] == ['original_cat']
    assert result['age_qcut'] == ['original_age']
    assert result['cat__missing'] == ['original_cat']


def test_selection_prefers_fewer_originals_not_fewer_dummies():
    from mepram.production.select_model import select
    base = dict(target='x', target_contract={'name': 'x'}, data_sha256='same',
                patient_split_sha256='same', cv_assignments_sha256='same',
                model_sha256='m', metadata_sha256='m', contract_sha256='m',
                feature_map_sha256='m', feature_budget_unit='original',
                cv_average_precision=.8)
    rows = [dict(base, stage_dir='a', n_model_features=40, n_original_features=10),
            dict(base, stage_dir='b', n_model_features=20, n_original_features=15)]
    assert select(rows, 'x')['selected']['stage_dir'] == 'a'


def test_group_selector_survives_preprocessing_and_correlation(monkeypatch):
    import pytest
    pd = pytest.importorskip('pandas')
    pytest.importorskip('sklearn')
    from mepram.ml_benchmark.pipeline import BenchmarkPreprocessor, CorrelationFilter, ShapRFECVSelector
    X = pd.DataFrame({'age': [10., 20., 30., 40.], 'kind': ['a', 'b', 'a', 'b']})
    prep = BenchmarkPreprocessor(numeric_columns=['age'], categorical_columns=['kind'], categorical_handling='one_hot', scale='none')
    encoded = prep.fit_transform(X)
    encoded = CorrelationFilter(enabled=False).fit_transform(encoded)
    selector = ShapRFECVSelector(strategy='shap_rfecv', max_features=1,
                               original_feature_map={'age': ['age'], 'kind': ['kind']})
    monkeypatch.setattr(selector, '_shap_importance', lambda X, y: pd.DataFrame({
        'feature': list(X.columns), 'mean_abs_shap': [1. if f == 'age' else 3. for f in X.columns]}))
    selected = selector.fit_transform(encoded, [0, 1, 0, 1])
    assert selected.shape[1] == 2
    assert selector.selected_original_features_ == ['kind']
