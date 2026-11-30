"""Stable, collision-safe episode identifiers shared by all pipeline stages."""
from urllib.parse import quote

import pandas as pd

EPISODE_KEYS = ['record_id', 'fecha_ingreso', 'fecha_hemocultivo', 'hospital']


def add_episode_id(frame, *, required=False, overwrite=False):
    """Return a copy with canonical IDs; never use row position to disambiguate.

    Format: escaped record_id|ISO admission date|ISO culture date|uppercase hospital.
    Escaping percent and pipes makes distinct component tuples unambiguous.
    Generic non-cohort datasets may omit all episode fields unless required.
    """
    missing = set(EPISODE_KEYS) - set(frame.columns)
    if missing:
        if required or 'episode_id' in frame or set(EPISODE_KEYS) - missing:
            raise ValueError(f'Cannot construct episode_id; missing columns: {sorted(missing)}')
        return frame.copy()
    values = frame[EPISODE_KEYS].astype('string').apply(lambda col: col.str.strip())
    if values.isna().any().any() or values.eq('').any().any():
        raise ValueError('episode_id requires nonmissing record_id, admission/culture dates and hospital')
    for column in ('fecha_ingreso', 'fecha_hemocultivo'):
        if not values[column].str.match(r'^\d{4}-\d{2}-\d{2}(?:[ T].*)?$').all():
            raise ValueError(f'episode_id requires ISO dates in {column}')
        parsed = pd.to_datetime(values[column].str.slice(0, 10), format='%Y-%m-%d', errors='coerce')
        if parsed.isna().any():
            raise ValueError(f'episode_id contains invalid dates in {column}')
        values[column] = parsed.dt.strftime('%Y-%m-%d')
    values['hospital'] = values['hospital'].str.upper()
    ids = values.apply(lambda row: '_'.join(quote(str(value), safe='') for value in row), axis=1)
    if ids.duplicated().any():
        raise ValueError('Duplicate episode_id: the four episode key columns must uniquely identify each row')
    if 'episode_id' in frame and not overwrite and not frame['episode_id'].astype('string').eq(ids).fillna(False).all():
        raise ValueError('episode_id does not match the canonical episode keys; regenerate preprocessing')
    result = frame.copy()
    result['episode_id'] = ids
    return result


def attach_episode_ids(predictions, episodes):
    """Join identifiers using original row indices, preserving prediction order."""
    if 'episode_id' in episodes:
        predictions = predictions.copy()
        predictions['episode_id'] = predictions['row_index'].map(episodes['episode_id'])
        if predictions['episode_id'].isna().any():
            raise ValueError('Prediction rows do not align with episode identifiers')
    return predictions
