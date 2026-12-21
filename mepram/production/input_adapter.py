"""Release input validation, frozen numeric recoding and fitted model transforms.

History aggregates and categorical/domain mappings must already be supplied.
This module never fits preprocessing on prediction requests.
"""
import argparse
import json
from pathlib import Path
import re

import numpy as np
import pandas as pd


def numeric_rules(logs):
    """Extract only transformation parameters, never patient-specific audit data."""
    config = next((log.get('metadata', {}).get('config_values') for log in logs
                   if log.get('metadata', {}).get('config_values')), {})
    rules = {'thresholds': config.get('SIGNOS_THRESHOLDS', {}),
             'numeric_columns': sorted(set(config.get('SIGNOS_NUMERIC_COLUMNS', []) +
                                           config.get('SEPSIS_NUMERIC_COLUMNS', [])) - {'lactato_serico'}),
             'quartiles': {}}
    number = r'[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?'
    for log in logs:
        if log.get('table_name') not in ('tbl_signos', 'tbl_sepsis'):
            continue
        for change in log.get('created_variables', []):
            how = change.get('how', '')
            if 'pd.qcut' not in how:
                continue
            bounds = re.search(r'IQR limits lower=('+number+r'), upper=('+number+r')', how)
            intervals = re.findall(r'(\d+): ('+number+r') to ('+number+r')', how)
            if not bounds or not intervals:
                raise ValueError('Cannot recover frozen recoding parameters: '+str(change.get('target')))
            if any(int(row[0]) != i for i, row in enumerate(intervals)):
                raise ValueError('Non-contiguous recoding categories')
            bins = [float(intervals[0][1])] + [float(row[2]) for row in intervals]
            if any(float(intervals[i][1]) != bins[i] for i in range(len(intervals))) or any(a >= b for a,b in zip(bins,bins[1:])):
                raise ValueError('Invalid frozen quartile boundaries')
            rules['quartiles'][change['source']] = dict(target=change['target'], bins=bins,
                                                        lower=float(bounds[1]), upper=float(bounds[2]))
    return rules


def recode_numeric(frame, rules):
    from mepram.preprocess.preprocess_pipeline import extract_numeric
    frame = frame.copy()
    for column in rules['numeric_columns']:
        if column in frame:
            frame[column] = extract_numeric(frame[column])
    # Flags were derived BEFORE IQR cleaning in the source preprocessing.
    thresholds = rules['thresholds']
    if 'temperatura' in frame and thresholds:
        values = frame['temperatura']
        frame['hipotermia_hipertermia'] = pd.Series(np.where(
            values >= thresholds['temperatura_fever_min'], 2,
            np.where(values >= thresholds['temperatura_normal_min'], 0, 1)), index=frame.index).where(values.notna())
    for column, target, key, op in (
        ('tension_arterial','hipotension','tension_arterial_hypotension_max','le'),
        ('frec_respiratoria','taquipnea','frec_respiratoria_taquipnea_min','gt'),
        ('frec_cardiaca','taquicardia','frec_cardiaca_taquicardia_min','gt'),
        ('saturacion_o2','hipoxemia','saturacion_o2_hipoxemia_max','le')):
        if column in frame and key in thresholds:
            fallback = frame[target] if target in frame else np.nan
            frame[target] = getattr(frame[column], op)(thresholds[key]).astype(float).where(frame[column].notna(), fallback)
    for column, spec in rules['quartiles'].items():
        if column not in frame:
            continue
        values = frame[column].where(frame[column].between(spec['lower'], spec['upper']))
        frame[column] = values
        # Out-of-training-range values yield missing categories, not newly fitted bins.
        frame[spec['target']] = pd.cut(values, bins=spec['bins'], labels=False,
                                      include_lowest=True, right=True)
    return frame


class InputAdapter:
    def __init__(self, release, target):
        self.root = Path(release)
        self.contract = json.loads((self.root/'input_contract.json').read_text())
        if target not in self.contract['targets']:
            raise ValueError('Unknown target: '+target)
        self.target = target
        self.required = self.contract['targets'][target]['input_features']

    def prepare(self, records, recode=False, input_kind="analytical"):
        frame = records.copy() if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
        if frame.empty:
            raise ValueError('At least one input record is required')
        if not frame.columns.is_unique:
            raise ValueError('Duplicate input columns')
        if input_kind == 'clinical':
            from .clinical_inputs import clinical_frame
            rules = self.contract.get('clinical_recoding')
            if rules is None:
                raise ValueError('No validated original-clinical-input adapter was supplied at export')
            frame = clinical_frame(frame, rules, self.contract['numeric_recoding'], self.required)
        elif input_kind != 'analytical':
            raise ValueError('Unknown input kind: '+input_kind)
        if recode and input_kind != 'clinical':
            rules = self.contract.get('numeric_recoding')
            if rules is None:
                raise ValueError('No audited numeric recoding parameters were supplied at export')
            frame = recode_numeric(frame, rules)
        missing = sorted(set(self.required)-set(frame.columns))
        if missing:
            raise ValueError('Missing derived inputs: '+', '.join(missing)+
                             '. Supply history aggregates/domain-coded fields; this adapter cannot infer them from flat vital signs.')
        return frame.loc[:, self.required]

    def transform(self, records, component=None, recode=False):
        """Return estimator inputs for inspection; do not send these to predict.py."""
        import joblib
        frame = self.prepare(records, recode)
        components = self.contract['targets'][self.target]['components']
        component = component or self.target
        if component not in components:
            raise ValueError('Component must be one of '+str(components))
        model = joblib.load(self.root/'models'/component/'model.joblib')
        # Transform using exactly the fitted pipeline, excluding only the estimator.
        result = model.pipeline[:-1].transform(frame.loc[:, model.input_features])
        if hasattr(result, 'toarray'):
            result = result.toarray()
        return result if isinstance(result, pd.DataFrame) else pd.DataFrame(result, index=frame.index)


def main(release):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('target')
    parser.add_argument('input', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--input-kind', choices=['clinical','analytical'], default='clinical')
    parser.add_argument('--recode-numeric', action='store_true',
                        help='Input has original numeric vital signs/scores plus required mapped/history fields')
    parser.add_argument('--transform-component', help='Optionally output the fitted estimator matrix for this component')
    args = parser.parse_args()
    adapter = InputAdapter(release, args.target)
    frame = pd.read_json(args.input) if args.input.suffix == '.json' else pd.read_csv(args.input)
    prepared = adapter.prepare(frame, args.recode_numeric, args.input_kind)
    if args.transform_component:
        prepared = adapter.transform(prepared, args.transform_component)
    if args.output.exists():
        raise FileExistsError(args.output)
    prepared.to_csv(args.output, index=False)


def write_adapter(release, entries, cascades, sample, audit=None, feature_map=None, reference_database=None):
    """Write a portable input contract and validate transformations against source rows."""
    from .export_model import sha256
    root = Path(release)
    lineage = json.loads(Path(feature_map).read_text())['transformed_to_original'] if feature_map else {}
    contract = dict(version=1, targets={}, original_dependencies={},
                    boundary='Derived analytical predictors. Optional numeric recoding covers vital signs and scores only; '
                             'history aggregates, focus labels, lactate domain codes and other categorical recodes must be supplied.',
                    numeric_recoding=numeric_rules(json.loads(Path(audit).read_text())) if audit else None,
                    audit_sha256=sha256(audit) if audit else None,
                    feature_map_sha256=sha256(feature_map) if feature_map else None)
    for entry in entries:
        target = entry['target']; components = [target]
        if target in cascades:
            components.insert(0, cascades[target]['gate_target'])
        required = sorted({f for component in components for f in json.loads(
            (root/'models'/component/'model_metadata.json').read_text())['input_features']})
        contract['targets'][target] = dict(input_features=required, components=components)
        contract['original_dependencies'].update({f: lineage.get(f) for f in required})
    frame = pd.read_csv(sample)
    checked = []
    if contract['numeric_recoding']:
        for source, rule in contract['numeric_recoding']['quartiles'].items():
            if source not in frame or rule['target'] not in frame:
                continue
            values = pd.to_numeric(frame[source], errors='raise')
            values = values.where(values.between(rule['lower'], rule['upper']))
            expected = pd.cut(values, bins=rule['bins'], labels=False, include_lowest=True)
            actual = pd.to_numeric(frame[rule['target']], errors='raise')
            if not np.allclose(expected.to_numpy(dtype=float), actual.to_numpy(dtype=float), equal_nan=True):
                raise ValueError('Audited recoding does not reproduce sample column: '+rule['target'])
            checked.append(rule['target'])
    contract['recoding_validation'] = dict(checked_columns=checked,
        note='Frozen quartile categories checked against available sample columns. Does not validate all upstream derivations.')
    if reference_database is not None:
        if audit is None:
            raise ValueError('Original clinical adapter requires the preprocessing audit')
        from .clinical_inputs import build_clinical_rules, flat_reference, clinical_frame
        required = sorted(contract['original_dependencies'])
        rules = build_clinical_rules(audit, reference_database, required)
        reference = flat_reference(reference_database)
        keys = ['person_id','fecha_ingreso_urgencias']
        if not set(keys).issubset(frame):
            raise ValueError('Clinical adapter validation sample requires patient/admission identifiers')
        # Alignment identifiers never become model features or get packaged.
        for key in keys:
            reference[key] = reference[key].astype(str)
        identifiers = frame[keys].astype(str)
        raw = identifiers.merge(reference, on=keys, how='left', validate='one_to_one', indicator=True)
        if not raw['_merge'].eq('both').all():
            raise ValueError('Reference source does not cover every validation sample admission')
        converted = clinical_frame(raw, rules, contract['numeric_recoding'], required)
        mismatches = []
        for name in required:
            actual, expected = converted[name], frame[name].reset_index(drop=True)
            if pd.api.types.is_numeric_dtype(expected):
                equal = np.allclose(pd.to_numeric(actual, errors='raise').to_numpy(dtype=float),
                                    expected.to_numpy(dtype=float), equal_nan=True)
            else:
                equal = actual.fillna('<missing>').astype(str).equals(expected.fillna('<missing>').astype(str))
            if not equal:
                mismatches.append(name)
        if mismatches:
            raise ValueError('Clinical adapter does not reproduce training predictor columns: '+str(mismatches))
        contract['clinical_recoding'] = rules
        contract['boundary'] = 'Flat original clinical records (CSV/JSON), with aligned arrays for repeated symptom/infection/antibiotic fields, or explicit analytical predictor records.'
        fields = list(rules['scalar_fields']) + [rules['date_field']]
        fields += [f for group in rules['repeat_fields'].values() for f in group]
        fields += ['taquicardia','taquipnea','hipoxemia','hipotension']
        # No real patient rows: a blank schema/template only.
        (root/'clinical_input_template.json').write_text(json.dumps([{f: None for f in fields}], indent=2))
        import csv
        with (root/'clinical_input_template.csv').open('w', newline='') as stream:
            csv.writer(stream).writerow(fields)
        contract['clinical_input_notes'] = [
            'Use the original source coding for sex, comorbidities and clinical categories; lookup maps document accepted codes/labels.',
            'lactato_serico expects original category text: <= 2 millimole per liter maps to 0; other source categories map to 1 (including historical missing values).',
            'Optional recorded taquicardia/taquipnea/hipoxemia flags preserve the training fallback when the corresponding raw vital sign is missing.',
            'Null history is unknown and rejected; use explicit [] only for confirmed no history. Missing mapped symptom history reproduces training missingness.',
            'Histories require admission date, symptom labels and antibiotic dates/durations in addition to ranked source fields; the top-20 source union is not a complete flat input schema.']
        contract['clinical_validation'] = dict(rows=len(frame), predictor_columns=len(required),
            status='all_required_predictors_match_training_sample', reference_database_sha256=sha256(reference_database))
    (root/'input_contract.json').write_text(json.dumps(contract, indent=2, allow_nan=False))
    (root/'prepare_inputs.py').write_text('''"""Prepare derived predictor inputs or inspect fitted transformations."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'source'))
from mepram.production.input_adapter import InputAdapter, main
if __name__ == '__main__':
    main(ROOT)
''')
    for target in contract['targets']:
        prepared = InputAdapter(root, target).prepare(frame)
        assert list(prepared.columns) == contract['targets'][target]['input_features']
    return contract
