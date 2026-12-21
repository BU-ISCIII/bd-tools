"""Build auditable original-variable lineage from preprocessing audit logs."""
import argparse
import json
from pathlib import Path


def values(value):
    return [value] if isinstance(value, str) else list(value or [])


def build_map(logs):
    lineage, relations = {}, []
    for log in logs:
        for column in log.get('input_columns', []):
            lineage.setdefault(column, {column})
        for kind in ('transformed_variables', 'recoded_variables', 'created_variables'):
            for change in log.get(kind, []):
                sources, targets = values(change.get('source')), values(change.get('target'))
                sources = [s for s in sources if '*' not in s]
                for target in targets:
                    if '*' in target or not sources:
                        continue
                    # Batch identity operations are independent, not many-to-many.
                    parents = [target] if target in sources else sources
                    # Audit entries may batch several one-hot encodings.
                    if 'one-hot' in change.get('how', '').lower():
                        matches = [s for s in sources if target.startswith(s + '_')]
                        if len(matches) == 1:
                            parents = matches
                    roots = set().union(*(lineage.get(s, {s}) for s in parents))
                    lineage[target] = roots
                    relations.append(dict(table=log.get('table_name'), source=parents,
                                          target=target, how=change.get('how', '')))
        for column in log.get('output_columns', []):
            lineage.setdefault(column, {column})
    mapping = {k: sorted(v) for k, v in sorted(lineage.items())}
    reverse = {}
    for feature, originals in mapping.items():
        for original in originals:
            reverse.setdefault(original, []).append(feature)
    return dict(version=1, transformed_to_original=mapping, original_to_transformed=reverse,
                relations=relations, note='Audit-derived dependencies; review clinical meaning, joins and composite variables before using as a clinician questionnaire.')


def resolve_model_map(preprocessor, mapping):
    """Use fitted encoder provenance (including sanitized names), never prefix guesses."""
    inputs = list(preprocessor.numeric_columns) + list(preprocessor.categorical_columns)
    local = {name: name for name in inputs}
    for name in preprocessor.numeric_columns:
        local.setdefault(name + '_qcut', name)
        local[name + '__missing'] = name
    for name in preprocessor.categorical_columns:
        local[name + '__missing'] = name
    encoder = preprocessor.one_hot_encoder_
    if encoder is not None:
        columns = preprocessor.kept_categorical_columns_
        names = iter(encoder.get_feature_names_out(columns))
        for column, categories in zip(columns, encoder.categories_):
            for _ in categories:
                local[next(names)] = column
    result = {}
    for before, after in preprocessor.feature_name_mapping_.items():
        source = local[before]
        if source not in mapping or not mapping[source]:
            raise ValueError(f'Missing original-feature lineage: {source}')
        result[after] = list(mapping[source])
    return result


def select_groups(importances, mapping, budget):
    """Sum absolute SHAP per original; split shared contributions equally."""
    scores = {}
    for row in importances:
        roots = mapping[row['feature']]
        for root in roots:
            scores[root] = scores.get(root, 0.) + float(row['mean_abs_shap']) / len(roots)
    ranked = sorted(scores, key=lambda k: (-scores[k], k))
    chosen = ranked[:budget]
    features = [f for f, roots in mapping.items() if set(roots).issubset(chosen)]
    if not features:
        raise ValueError('Original-variable budget leaves no complete feature dependencies')
    used = sorted(set().union(*(set(mapping[f]) for f in features)))
    return features, used, [{'original_feature': k, 'importance': scores[k]} for k in ranked]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    result = build_map(json.loads(args.log.read_text()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)


if __name__ == '__main__':
    main()
