"""Merge hospital XLSX exports using reviewed episode decisions.
Reference: playground/notebooks/cohort_preprocessing.ipynb. Review joins use
identity rather than row position; prior treatments stay attached to their own
culture, with one complete course per slot. No notebook execution is required.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
import time
import re
from datetime import date, datetime
from pathlib import Path
import pandas as pd
import yaml
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bacthecom.episode_identity import add_episode_id
ROOT = Path(__file__).resolve().parents[4]
DEFAULT_DATA_DIR = ROOT / 'ANALYSIS/01-PREPROCESS/00-data'
DEFAULT_CONFIG = Path(__file__).resolve().parent / 'config/merging_cohort.yml'
EPISODE_KEYS = ['record_id', 'fecha_ingreso', 'fecha_hemocultivo']
TREATMENT_FIELDS = ['antimicrobiano_previo', 'atc_antib_prev',
                    'fecha_inicio_antib_previo', 'fecha_fin_antib_previo',
                    'dias_trat_antimicrobiano', 'via_administ_antib_prev']
TREATMENT_PATTERN = re.compile(r'^(' + '|'.join(TREATMENT_FIELDS) + r')_(\d+)$')
HISTORY_FIELDS = [
    'fecha_episodio_previo', 'microorganism_episodio_previo', 'feno_resist_infec_prev',
    'especimen_previo', 'cultivo_previo', 'area_hosp_infecc_previa',
    *[f'resultado_antibiograma_infec_previa_{kind}{cmi}' for kind in 'rsi' for cmi in ['', '_cmi']],
]
HISTORY_PROVENANCE = ['microbiology_prev_source_sheet', 'microbiology_prev_source_rows']
HISTORY_PATTERN = re.compile(r'^(' + '|'.join(HISTORY_FIELDS + HISTORY_PROVENANCE) + r')_(\d+)$')
def attach_dated_previous_microbiology(frame, treatment, sheet, audit):
    """Attach dated prior isolates using one deduplication and lookup per patient.

    Preserves original treatment-sheet isolate ordering and source row provenance.
    History is intentionally wide to preserve the original output contract.
    """
    keys = ['record_id', 'fecha_hemocultivo']
    require_keys(frame, keys, 'current microbiology')
    require_keys(treatment, keys, 'dated previous microbiology')
    source_columns = {'microorganismo': 'microorganism_episodio_previo',
                      'fenotipo_resistencia': 'feno_resist_infec_prev'}
    available = [c for c in source_columns if c in treatment]
    if not available:
        raise ValueError(f'{sheet}: no configured organism/phenotype fields')
    slots = [int(m.group(2)) for c in frame if (m := HISTORY_PATTERN.fullmatch(c))]
    offset = max(slots, default=0)
    isolate_keys = ['fecha_hemocultivo', *(['id_hemocultivo'] if 'id_hemocultivo' in treatment else []), *available]
    # Group once, retaining the original first-occurrence order for isolates.
    # Use the ORIGINAL row index when writing Excel source-row provenance.
    t = treatment.reset_index(drop=True).copy()
    t['_excel_row'] = t.index + 2
    grouped = t.groupby(['record_id', *isolate_keys], sort=False, dropna=False, observed=True)
    isolates = grouped.agg(_source_rows=('_excel_row', lambda x: '; '.join(map(str, x))))
    isolates = isolates.reset_index()
    # Each patient is indexed once, rather than filtering the full treatment
    # frame and regrouping all its previous isolates for every culture date.
    patients = {}
    for patient, grp in isolates.groupby('record_id', sort=False, dropna=False):
        patients[patient] = (grp['fecha_hemocultivo'].to_numpy(), grp.to_dict('records'))
    records = []
    linked = 0
    dated_windows = {30: 0, 90: 0}
    for patient, current_dates in frame[keys].drop_duplicates().groupby('record_id', sort=False, dropna=False):
        previous_data = patients.get(patient)
        for current_date in current_dates['fecha_hemocultivo']:
            row = {'record_id': patient, 'fecha_hemocultivo': current_date}
            if previous_data is not None:
                dates, data = previous_data
                # Dates are not necessarily sorted in source Excel; select
                # based on date but retain the original isolate slot order.
                prior = [rec for d, rec in zip(dates, data) if d < current_date]
                if prior:
                    most_recent = max(rec['fecha_hemocultivo'] for rec in prior)
                    delta = (current_date - most_recent).days
                    for window in dated_windows:
                        dated_windows[window] += int(1 <= delta <= window)
                for slot, rec in enumerate(prior, offset + 1):
                    for column in available:
                        row[f'{source_columns[column]}_{slot}'] = rec[column]
                    row[f'fecha_episodio_previo_{slot}'] = rec['fecha_hemocultivo']
                    row[f'microbiology_prev_source_sheet_{slot}'] = sheet
                    row[f'microbiology_prev_source_rows_{slot}'] = rec['_source_rows']
                linked += len(prior)
            records.append(row)
    history = pd.DataFrame.from_records(records) if records else pd.DataFrame(columns=keys)
    audit['previous_microbiology'] = {
        'sheet': sheet, 'role': 'previous_infection',
        'interpretation_source': 'Data-owner date-based history instruction, 2026-10-01',
        'join_keys': ['record_id'], 'source_date': 'fecha_hemocultivo',
        'source_fields': source_columns, 'distinct_parent_isolate_records': linked,
        'current_patient_dates_with_history_30d': dated_windows[30],
        'current_patient_dates_with_history_90d': dated_windows[90],
        'date_policy': 'Source culture date strictly before Hoja1 culture date for the same patient; include prior admissions; exclude same-day/future records.',
        'deduplication': 'One dated culture/organism/phenotype record despite repeated antibiotic rows.',
        'resistance_policy': 'Explicit prior phenotype or organism annotations only; no inference from drug exposure.',
    }
    return frame.merge(history, on=keys, how='left', validate='many_to_one')

def attach_previous_microbiology(frame, treatment, sheet, audit):
    """Data-owner-confirmed prior organisms; parent culture dates are not history dates."""
    keys = [*EPISODE_KEYS, 'id_hemocultivo']
    require_keys(treatment, keys, 'previous microbiology')
    slots = sorted({int(m.group(2)) for c in frame if (m := HISTORY_PATTERN.fullmatch(c))})
    offset = max(slots, default=0)
    records = []
    source_columns = {'microorganismo': 'microorganism_episodio_previo',
                      'fenotipo_resistencia': 'feno_resist_infec_prev'}
    available = [c for c in source_columns if c in treatment]
    if not available:
        raise ValueError(f'{sheet}: no configured organism/phenotype fields')
    for identity, group in treatment.groupby(keys, sort=False, dropna=False):
        row = dict(zip(keys, identity))
        populated = group.loc[group[available].notna().any(axis=1)]
        for slot, (_, isolates) in enumerate(populated.groupby(available, sort=False, dropna=False), offset + 1):
            for column in available:
                row[f'{source_columns[column]}_{slot}'] = isolates[column].iloc[0]
            # Antibiotic dates and the parent fecha_hemocultivo cannot date this isolate.
            row[f'fecha_episodio_previo_{slot}'] = pd.NaT
            row[f'microbiology_prev_source_sheet_{slot}'] = sheet
            row[f'microbiology_prev_source_rows_{slot}'] = '; '.join(str(i + 2) for i in isolates.index)
        records.append(row)
    history = pd.DataFrame(records, columns=None if records else keys)
    audit['previous_microbiology'] = {
        'sheet': sheet, 'role': 'previous_infection',
        'interpretation_source': 'Explicit data-owner confirmation, 2026-09-24; reconfirmed 2026-09-29',
        'source_fields': {c: source_columns[c] for c in available},
        'source_rows_with_microbiology': int(treatment[available].notna().any(axis=1).sum()),
        'distinct_parent_isolate_records': int(sum(history[c].notna().sum() for c in history
            if c.startswith('microbiology_prev_source_sheet_'))),
        'date_policy': 'Undated prior history; current culture and antibiotic dates are not prior isolate dates.',
        'deduplication': 'Distinct organism/phenotype pairs per parent culture; repeated antibiotic rows contribute once.',
        'resistance_policy': 'Explicit prior phenotype or organism-name annotations only; never inferred from drug exposure.',
    }
    return frame.merge(history, on=keys, how='left', validate='many_to_one')
def history_records(group, columns):
    """Preserve whole historical isolates across same-day current cultures."""
    slots = sorted({int(HISTORY_PATTERN.fullmatch(c).group(2)) for c in columns})
    records = {}
    for source in group[columns].to_dict('records'):
        for slot in slots:
            record = {f: source.get(f'{f}_{slot}', pd.NA) for f in HISTORY_FIELDS}
            if all(pd.isna(v) for v in record.values()):
                continue
            key = tuple(None if pd.isna(v) else str(v) for v in record.values())
            if key not in records:
                records[key] = record | {f: pd.NA for f in HISTORY_PROVENANCE}
            for field in HISTORY_PROVENANCE:
                records[key][field] = unique_text(pd.Series(
                    [records[key][field], source.get(f'{field}_{slot}', pd.NA)]))
    return list(records.values())
def canonical_name(value, aliases):
    name = re.sub(r'\s+', '_', str(value).strip().lower())
    name = aliases.get(name, name)
    name = re.sub(r'^(antimicrobiano_previo|atc_antib_prev|dias_trat_antimicrobiano|via_administ_antib_prev)_prev_(\d+)$', r'\1_\2', name)
    return re.sub(r'^fecha_antib_previo(?=_|$)', 'fecha_inicio_antib_previo', name)
def identifier(value):
    if pd.isna(value):
        return pd.NA
    if isinstance(value, (int, float)) and float(value).is_integer():
        return str(int(value))
    return str(value).strip()
def date_value(value):
    if pd.isna(value):
        return pd.NaT
    if isinstance(value, (datetime, date, pd.Timestamp)):
        return pd.Timestamp(value).normalize()
    if isinstance(value, (int, float)):
        # Excel serial dates, not nanoseconds since 1970.
        if 1 <= value <= 100000:
            return (pd.Timestamp('1899-12-30') + pd.to_timedelta(value, unit='D')).normalize()
        return pd.NaT
    text = str(value).strip()
    parsed = pd.to_datetime(text, dayfirst=not bool(re.match(r'^\d{4}-', text)), errors='coerce')
    return parsed.normalize() if pd.notna(parsed) else pd.NaT
def normalize_frame(frame, config, audit):
    columns = {}
    names = [canonical_name(c, config.get('column_aliases', {})) for c in frame.columns]
    seen = {}
    for original, roles in config.get('duplicate_column_roles', {}).items():
        if names.count(original) > 1 and names.count(original) != len(roles):
            raise ValueError(f'Unexpected number of {original} columns; review duplicate_column_roles')
    for pos, source in enumerate(frame.columns):
        name = names[pos]
        roles = config.get('duplicate_column_roles', {}).get(name)
        if roles and names.count(name) > 1:
            occurrence = seen.get(name, 0)
            seen[name] = occurrence + 1
            audit.setdefault('disambiguated_columns', []).append(
                {'source': str(source), 'position': pos, 'target': roles[occurrence]})
            name = roles[occurrence]
        values = frame.iloc[:, pos].map(lambda v: v.strip() if isinstance(v, str) else v)
        values = values.mask(values.isin(config.get('missing_tokens', [''])))
        if name.startswith('fecha_'):
            dates = values.map(date_value)
            audit.setdefault('invalid_dates', {})[name] = int((values.notna() & dates.isna()).sum())
            values = pd.to_datetime(dates)
        if name in {'record_id', 'id_hemocultivo'}:
            values = values.map(identifier)
        if name in columns:
            previous = columns[name]
            conflict = previous.notna() & values.notna() & ~previous.eq(values).fillna(False)
            if conflict.any():
                raise ValueError(f'Conflicting duplicate/alias column {name}: {int(conflict.sum())} rows')
            values = previous.combine_first(values)
            audit.setdefault('coalesced_columns', []).append(name)
        if name != str(source):
            audit.setdefault('renamed_columns', {})[str(source)] = name
        columns[name] = values
    return pd.DataFrame(columns, index=frame.index)
def read_sheet(path, sheet, config, audit):
    # Preserve duplicate names for conflict checks instead of pandas .1 mangling.
    source_name = (Path(path).name if not isinstance(path, pd.ExcelFile)
                   else str(getattr(path, '_io', 'workbook.xlsx')))
    raw = pd.read_excel(path, sheet_name=sheet, header=None, dtype=object, engine='openpyxl')
    if raw.empty:
        raise ValueError(f'Empty sheet: {source_name}:{sheet}')
    header = raw.iloc[0]
    populated = header.notna()
    if raw.iloc[1:, (~populated).to_numpy()].notna().any().any():
        raise ValueError(f'Populated columns without headers: {source_name}:{sheet}')
    frame = raw.iloc[1:, populated.to_numpy()].copy()
    frame.columns = header[populated].tolist()
    frame = frame.dropna(how='all').reset_index(drop=True)
    audit['input_rows'] = len(frame)
    return normalize_frame(frame, config, audit)
def require_keys(frame, keys, context):
    absent = set(keys) - set(frame)
    if absent:
        raise ValueError(f'{context}: missing columns {sorted(absent)}')
    if frame[keys].isna().any().any():
        raise ValueError(f'{context}: missing/invalid episode keys {keys}')
def select_reviewed(frame, review, config, audit):
    keys = [*EPISODE_KEYS, 'microorganismo']
    if 'id_hemocultivo' in frame and 'id_hemocultivo' in review:
        keys.append('id_hemocultivo')
    require_keys(frame, EPISODE_KEYS, 'cohort')
    require_keys(review, EPISODE_KEYS, 'review')
    if not set([*keys, 'estado']).issubset(review):
        raise ValueError('Review lacks episode identity columns or estado')
    # Reviewed duplicates can have different decisions (keep one, remove its
    # duplicate). The review's explicit row ID disambiguates them, but only when
    # every patient/admission/culture/isolate identity also matches.
    frame = frame.copy()
    review = review.copy()
    if '_id_fila' in review:
        row_ids = pd.to_numeric(review['_id_fila'], errors='coerce')
        if row_ids.isna().any() or not row_ids.eq(row_ids.round()).all() or row_ids.duplicated().any():
            raise ValueError('Review _id_fila must contain unique integer source-row IDs')
        review['_source_row_id'] = row_ids.astype(int)
        if '_source_row_id' not in frame:
            frame['_source_row_id'] = range(len(frame))
        keys.append('_source_row_id')
        audit['review_matching'] = 'Explicit _id_fila plus validated patient/admission/culture/isolate identity'
    else:
        audit['review_matching'] = 'Unique patient/admission/culture/isolate identity'
    decisions = review[[*keys, 'estado']].copy()
    decisions['estado'] = decisions.estado.astype('string').str.strip().str.upper()
    if not decisions.estado.isin([config['review_keep'], config['review_drop']]).all():
        raise ValueError('Missing or unrecognized review status')
    decisions = decisions.drop_duplicates()
    if decisions.duplicated(keys).any():
        raise ValueError('Conflicting review decisions for the same culture/isolate')
    joined = frame.merge(decisions, on=keys, how='left', validate='many_to_one', indicator=True)
    if joined['_merge'].ne('both').any():
        raise ValueError('Source rows lack matching reviewed episodes; review files may be stale')
    matched = decisions.merge(frame[keys].drop_duplicates(), on=keys, how='left', indicator=True)
    if matched['_merge'].ne('both').any():
        raise ValueError('Review contains episodes absent from the source workbook')
    keep = joined.estado.eq(config['review_keep'])
    audit['review_kept_rows'] = int(keep.sum())
    audit['review_removed_rows'] = int((~keep).sum())
    if '_source_row_id' in joined:
        audit['review_removed_source_row_ids'] = joined.loc[~keep, '_source_row_id'].tolist()
    return joined.loc[keep].drop(columns=['estado', '_merge', '_source_row_id'], errors='ignore').reset_index(drop=True)
def attach_treatments(frame, treatment, layout, audit):
    if layout == 'none':
        return frame
    keys = [*EPISODE_KEYS, 'id_hemocultivo']
    require_keys(frame, keys, 'treatment parent')
    require_keys(treatment, keys, 'treatment sheet')
    # Discharge and organism text are mutable descriptors, not culture identity.
    # One real VR row has different organism text between the two sheets.
    audit['treatment_join_keys'] = keys
    for descriptor in ['fecha_alta', 'microorganismo']:
        if descriptor in frame and descriptor in treatment:
            diagnostic = treatment[keys + [descriptor]].drop_duplicates().merge(
                frame[keys + [descriptor]].drop_duplicates(), on=keys + [descriptor],
                how='left', indicator=True)
            audit.setdefault('treatment_descriptor_mismatches', {})[descriptor] = int(diagnostic['_merge'].ne('both').sum())
    absent = set(keys) - set(treatment) | (set(keys) - set(frame))
    if absent:
        raise ValueError(f'Treatment join columns missing: {sorted(absent)}')
    audit['exact_duplicate_treatment_rows_removed'] = int(treatment.duplicated().sum())
    treatment = treatment.drop_duplicates().copy()
    if layout == 'long':
        absent = set(TREATMENT_FIELDS) - set(treatment)
        if absent:
            raise ValueError(f'Long treatment table lacks fields: {sorted(absent)}')
        treatment = treatment.sort_values(keys + ['fecha_inicio_antib_previo', 'fecha_fin_antib_previo'], kind='stable')
        # Nullable non-key values remain individual fields, not packed lists.
        treatment['_slot'] = treatment.groupby(keys, dropna=False).cumcount() + 1
        wide = treatment.set_index(keys + ['_slot'])[TREATMENT_FIELDS].unstack('_slot')
        wide.columns = [f'{field}_{slot}' for field, slot in wide.columns]
        treatment = wide.reset_index()
    else:
        treatment = treatment[keys + [c for c in treatment if TREATMENT_PATTERN.fullmatch(c)]].drop_duplicates()
        if treatment.duplicated(keys).any():
            raise ValueError('Conflicting wide treatment rows; cannot perform a many-to-many join')
    collision = (set(treatment) & set(frame)) - set(keys)
    if collision:
        raise ValueError(f'Treatment slots exist in both sheets: {sorted(collision)}')
    joined = frame.merge(treatment, on=keys, how='left', validate='many_to_one', indicator=True)
    audit['rows_without_treatment_sheet_match'] = int(joined['_merge'].eq('left_only').sum())
    joined['treatment_history_matched'] = joined['_merge'].eq('both').astype(int)
    unmatched = treatment[keys].merge(frame[keys].drop_duplicates(), on=keys, how='left', indicator=True)
    audit['treatment_keys_without_parent'] = int(unmatched['_merge'].eq('left_only').sum())
    if audit['treatment_keys_without_parent']:
        raise ValueError('Treatment sheet has unmatched parent cultures; check source versions/join keys')
    return joined.drop(columns='_merge')
def unique_text(values):
    parts = [part.strip() for value in values.dropna() for part in str(value).split(';') if part.strip()]
    return '; '.join(dict.fromkeys(parts)) if parts else pd.NA
def group_episodes(frame, hospital, config, audit):
    require_keys(frame, EPISODE_KEYS, hospital)
    if 'id_hemocultivo' not in frame:
        frame = frame.copy()
        frame['id_hemocultivo'] = frame.fecha_hemocultivo.dt.strftime('%Y_%m_%d') + '_' + frame.record_id
    before = len(frame)
    frame = frame.drop_duplicates()
    audit['exact_duplicate_episode_rows_removed'] = before - len(frame)
    rows, conflicts = [], {}
    treatment_columns = [c for c in frame if TREATMENT_PATTERN.fullmatch(c)]
    slots = sorted({int(c.rsplit('_', 1)[1]) for c in treatment_columns})
    history_columns = [c for c in frame if HISTORY_PATTERN.fullmatch(c)]
    for identity, group in frame.groupby(EPISODE_KEYS, sort=True, dropna=False):
        if len(group) == 1:
            row = group.iloc[0].drop(labels=treatment_columns + history_columns).to_dict()
        else:
            row = dict(zip(EPISODE_KEYS, identity))
            for column in frame.columns.difference([*EPISODE_KEYS, *treatment_columns, *history_columns], sort=False):
                values = group[column].dropna().drop_duplicates()
                if column == 'treatment_history_matched':
                    row[column] = values.max() if len(values) else pd.NA
                elif column in {'id_hemocultivo', 'microorganismo', 'fenotipo_resistencia'} or column.startswith('resultado_antibiograma'):
                    row[column] = unique_text(values)
                else:
                    if len(values) > 1:
                        conflicts[column] = conflicts.get(column, 0) + 1
                        if config['clinical_conflict_policy'] == 'error' or ('_prev' in column and re.search(r'_\d+$', column)):
                            raise ValueError(f'{hospital}: conflicting {column} in a same-day episode')
                    row[column] = values.iloc[0] if len(values) else pd.NA
        # Deduplicate whole courses across isolates, retaining attribute alignment.
        courses = {}
        for source in group[treatment_columns].to_dict('records'):
            for slot in slots:
                course = {f: source.get(f'{f}_{slot}', pd.NA) for f in TREATMENT_FIELDS}
                if all(pd.isna(v) for v in course.values()):
                    continue
                key = tuple(None if pd.isna(v) else str(v) for v in course.values())
                courses.setdefault(key, course)
        for slot, course in enumerate(courses.values(), 1):
            row.update({f'{field}_{slot}': value for field, value in course.items()})
        for slot, record in enumerate(history_records(group, history_columns), 1):
            row.update({f'{field}_{slot}': value for field, value in record.items()})
        rows.append(row)
    if not rows:
        raise ValueError(f'{hospital}: no reviewed episodes remain')
    episodes = pd.DataFrame(rows)
    # Ensure optional all-missing dates still have datetime dtype for CSV export.
    for column in episodes:
        if column.startswith('fecha_'):
            episodes[column] = pd.to_datetime(episodes[column])
    episodes = episodes.copy()  # Consolidate date-column blocks before adding metadata.
    audit['same_day_rows_collapsed'] = len(frame) - len(episodes)
    audit['clinical_conflicting_episode_counts'] = conflicts
    episodes['fecha_ingreso_original'] = episodes.fecha_ingreso
    gap = episodes.groupby(['record_id', 'fecha_ingreso_original']).fecha_hemocultivo.diff().dt.days
    limit = config['follow_up_days']
    new = gap.gt(limit)
    follow = gap.between(1, limit) if config['apply_gap_rule_after_review'] else pd.Series(False, index=episodes.index)
    episodes[f'episode_later_{limit}d'] = new.astype(int)
    episodes['episode_classification'] = 'first_culture'
    episodes.loc[new, 'episode_classification'] = 'new_sparse_episode'
    if config['apply_gap_rule_after_review']:
        episodes.loc[new, 'fecha_ingreso'] = episodes.loc[new, 'fecha_hemocultivo']
    audit['follow_up_episodes_removed'] = int(follow.sum())
    audit['later_episodes'] = int(new.sum())
    episodes = episodes.loc[~follow].copy()
    episodes.insert(0, 'hospital', hospital)
    episodes = add_episode_id(episodes, required=True, overwrite=True)
    # Preserve raw outcomes; preprocessing recalculates mortality targets.
    return episodes.reset_index(drop=True)
def clinical_recoding(frame, settings, config, audit):
    frame = frame.copy()
    if settings.get('use_x1000_counts'):
        for column in ['leucocitos', 'neutrofilos', 'linfocitos', 'plaquetas']:
            replacement = f'{column}_x1000'
            if replacement not in frame:
                raise ValueError(f'Missing configured VH blood-count column: {replacement}')
            frame[column] = frame.pop(replacement)
    for column in frame:
        values = frame[column]
        if pd.api.types.is_bool_dtype(values) or (values.notna().any() and values.dropna().map(lambda v: isinstance(v, bool)).all()):
            frame[column] = values.astype('Int64')
    original_consciousness = frame.get('somnolencia_estupor_coma')
    for column, mapping in [('sexo', settings['sex_map']),
                            ('somnolencia_estupor_coma', {'NORMAL': 0, 'SOMNOLENCIA': 1, 'ESTUPOR': 1, 'COMA': 1})]:
        if column in frame:
            text = frame[column].astype('string').str.strip().str.upper()
            values = text.map({**mapping, '0': 0, '1': 1, 'FALSE': 0, 'TRUE': 1})
            audit.setdefault('unknown_categorical_values', {})[column] = int((text.notna() & values.isna()).sum())
            frame[column] = values.astype('Int64')
    if 'somnolencia_estupor_coma' in frame:
        try:
            from preprocess_features import consciousness_flag
        except ImportError:  # pragma: no cover - package import path
            from .preprocess_features import consciousness_flag
        frame['somnolencia_estupor_coma'] = consciousness_flag(original_consciousness)
    if 'control_foco' in frame:
        text = frame.control_foco.astype('string').str.strip().str.lower()
        frame['control_foco'] = text.ne('no tiene').astype('Int64').where(text.notna())
    for column in config.get('numeric_columns', []):
        if column not in frame:
            continue
        text = frame[column].astype('string').str.replace(',', '.', regex=False).str.strip()
        # HUSC supplies age as strings such as ``71 años``; retain the numeric
        # component while leaving ordinary numeric values unchanged.
        if column == 'edad':
            text = text.str.extract(r'([-+]?\d+(?:\.\d+)?)', expand=False)
        lod = pd.to_numeric(text.str.extract(r'^<\s*([0-9]+(?:\.[0-9]+)?)$', expand=False), errors='coerce')
        numeric = pd.to_numeric(text, errors='coerce').astype('Float64')
        numeric = numeric.mask(lod.notna(), lod / math.sqrt(2))
        audit.setdefault('numeric_coercions', {})[column] = int((text.notna() & numeric.isna()).sum())
        audit.setdefault('below_detection_recodings', {})[column] = int(lod.notna().sum())
        frame[column] = numeric
    return frame
def fingerprint(path):
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(chunk)
    return {'path': str(path.resolve()), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}
def load_config(path):
    config = yaml.safe_load(path.read_text())
    if not isinstance(config, dict) or len(config.get('hospitals', {})) < 4:
        raise ValueError('Configure at least the four existing hospital inputs')
    if config['clinical_conflict_policy'] not in {'first_nonmissing', 'error'}:
        raise ValueError('Invalid clinical_conflict_policy')
    if config['schema_policy'] not in {'reference', 'reference_plus_treatment_slots', 'reference_plus_history_and_treatment_slots'}:
        raise ValueError('Invalid schema_policy')
    if config['reference_hospital'] not in config['hospitals']:
        raise ValueError('Missing reference hospital')
    if not isinstance(config['follow_up_days'], int) or config['follow_up_days'] < 1:
        raise ValueError('follow_up_days must be a positive integer')
    if not isinstance(config['apply_gap_rule_after_review'], bool):
        raise ValueError('apply_gap_rule_after_review must be a boolean')
    for settings in config['hospitals'].values():
        if settings.get('previous_microbiology_date_policy', 'linked_undated') not in {'linked_undated', 'patient_prior_culture'}:
            raise ValueError('Invalid previous_microbiology_date_policy')
        if settings.get('treatment_microbiology_role', 'none') not in {'none', 'previous_infection'}:
            raise ValueError('Invalid treatment_microbiology_role')
        if settings['treatment_layout'] not in {'none', 'wide', 'long'}:
            raise ValueError('Invalid treatment_layout')
    return config
def load_hospital(raw_dir, settings, config):
    audit, inputs = {}, []
    path = raw_dir / settings['file']
    inputs.append(fingerprint(path))
    layout = settings['treatment_layout']
    # Reuse the parsed workbook archive for the episode and treatment sheets.
    with pd.ExcelFile(path, engine='openpyxl') as workbook:
        frame = read_sheet(workbook, settings['sheet'], config, audit.setdefault('episode_sheet', {}))
        treatment = read_sheet(workbook, settings['treatment_sheet'], config, audit.setdefault('treatment_sheet', {})) if layout != 'none' else None
    frame['_source_row_id'] = range(len(frame))
    history_slots = sorted({int(m.group(2)) for c in frame if (m := HISTORY_PATTERN.fullmatch(c))})
    for slot in history_slots:
        columns = [f'{field}_{slot}' for field in HISTORY_FIELDS if f'{field}_{slot}' in frame]
        populated = frame[columns].notna().any(axis=1)
        frame[f'microbiology_prev_source_sheet_{slot}'] = pd.Series(settings['sheet'], index=frame.index).where(populated)
        frame[f'microbiology_prev_source_rows_{slot}'] = (frame['_source_row_id'] + 2).astype(str).where(populated)
    if layout != 'none' and settings.get('treatment_microbiology_role') == 'previous_infection':
        history_builder = attach_dated_previous_microbiology if settings.get('previous_microbiology_date_policy') == 'patient_prior_culture' else attach_previous_microbiology
        frame = history_builder(frame, treatment, settings['treatment_sheet'], audit)
    frame = attach_treatments(frame, treatment, layout, audit)
    review_file = settings.get('review_file')
    if review_file:
        review_path = raw_dir / review_file
        inputs.append(fingerprint(review_path))
        review = read_sheet(review_path, config['review_sheet'], config, audit.setdefault('review_sheet', {}))
        frame = select_reviewed(frame, review, config, audit)
    else:
        # Some finalized hospital exports, including HUSC, contain no separate
        # review workbook. Their rows are accepted as supplied and recorded as
        # unreviewed-source rows in the audit.
        audit['review_status'] = 'not_provided_source_rows_accepted'
        audit['review_kept_rows'] = len(frame)
        audit['review_removed_rows'] = 0
    return frame, audit, inputs
def merge_cohorts(raw_dir, config):
    cohorts, audits, inputs = {}, {}, []
    for hospital, settings in config['hospitals'].items():
        t0 = time.perf_counter()
        print(f'[{hospital}] Loading Excel, joining sheets and reviews...', flush=True)
        frame, audit, source_inputs = load_hospital(raw_dir, settings, config)
        print(f'[{hospital}] Loaded {len(frame):,} rows in {time.perf_counter()-t0:.1f}s', flush=True)
        audits[hospital] = audit
        inputs.extend(source_inputs)
        frame = clinical_recoding(frame, settings, config, audit)
        print(f'[{hospital}] Recoded; consolidating episodes...', flush=True)
        cohorts[hospital] = group_episodes(frame, hospital, config, audit)
        print(f'[{hospital}] {len(cohorts[hospital]):,} episodes; total {time.perf_counter()-t0:.1f}s', flush=True)
        audit['output_episodes'] = len(cohorts[hospital])
    columns = cohorts[config['reference_hospital']].columns.tolist()
    if config['schema_policy'] in {'reference_plus_treatment_slots', 'reference_plus_history_and_treatment_slots'}:
        columns += sorted({c for f in cohorts.values() for c in f if TREATMENT_PATTERN.fullmatch(c)} - set(columns))
    if config['schema_policy'] == 'reference_plus_history_and_treatment_slots':
        columns += sorted({c for f in cohorts.values() for c in f if HISTORY_PATTERN.fullmatch(c)} - set(columns))
    for hospital, frame in cohorts.items():
        audits[hospital]['columns_added_as_missing'] = sorted(set(columns) - set(frame))
        audits[hospital]['columns_excluded_by_reference_schema'] = sorted(set(frame) - set(columns))
    # Empty hospital cohorts contribute no rows and make pandas infer dtypes from
    # empty/all-NA placeholders during concat.  Exclude them before concatenating;
    # this keeps the reference schema and avoids the deprecated dtype inference.
    parts = [frame.reindex(columns=columns) for frame in cohorts.values() if not frame.empty]
    merged = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=columns)
    require_keys(merged, ['hospital', *EPISODE_KEYS, 'episode_id'], 'merged cohort')
    if merged.episode_id.duplicated().any() or merged.duplicated(['hospital', *EPISODE_KEYS]).any():
        raise ValueError('Duplicate final episode IDs/keys')
    return merged, {'hospitals': audits, 'inputs': inputs, 'config': config,
                    'output_rows': len(merged), 'output_columns': len(merged.columns),
                    'unique_episode_ids': int(merged.episode_id.nunique()),
                    'policy': 'Identity-based reviews; culture-specific treatments and confirmed prior microbiology; whole-record historical deduplication; same-day aggregation; notebook adjacent-culture gap rule.'}
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw-dir', type=Path, default=ROOT / 'ANALYSIS/01-PREPROCESS/00-data', help='Directory containing the four hospital XLSX exports and review files')
    parser.add_argument('--config-path', type=Path, default=DEFAULT_CONFIG)
    parser.add_argument('--output-path', type=Path, default=ROOT / 'ANALYSIS/01-PREPROCESS/00-data/merged_cohort.csv')
    parser.add_argument('--check-inputs', action='store_true', help='Read-only validation of sheets, joins, reviews and per-hospital episode rules; no output written')
    parser.add_argument('--overwrite', action='store_true', help='Explicitly replace existing CSV/audit outputs')
    args = parser.parse_args()
    config = load_config(args.config_path)
    if args.check_inputs:
        for hospital, settings in config['hospitals'].items():
            frame, audit, _ = load_hospital(args.raw_dir, settings, config)
            frame = clinical_recoding(frame, settings, config, audit)
            episodes = group_episodes(frame, hospital, config, audit)
            print(f"{hospital}: input joins and episode rules validated; {audit['review_kept_rows']} reviewed source rows, {len(episodes)} episodes", flush=True)
        print('Input validation complete; no cohort or audit files written.')
        return
    output = args.output_path
    audit_path = output.with_name(f'{output.stem}_merge_audit.json')
    if not args.overwrite and (output.exists() or audit_path.exists()):
        parser.error('Output already exists; choose a new --output-path or explicitly use --overwrite')
    merged, audit = merge_cohorts(args.raw_dir, config)
    audit['configuration_source'] = fingerprint(args.config_path)
    audit['script_source'] = fingerprint(Path(__file__).resolve())
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('w' if args.overwrite else 'x') as handle:
        merged.to_csv(handle, index=False, date_format='%Y-%m-%d')
    with audit_path.open('w' if args.overwrite else 'x') as handle:
        json.dump(audit, handle, indent=2, ensure_ascii=False)
    print(f'Merged {len(merged)} episodes from {len(config["hospitals"])} hospitals: {output}')
    print(f'Merge audit: {audit_path}')
if __name__ == '__main__':
    main()
