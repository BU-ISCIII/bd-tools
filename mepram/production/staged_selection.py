"""Select a shared gate using final, full-cohort subtype performance."""
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

from .collect_results import read, digest


def routing_signature(stage):
    summary = read(stage / 'summary.json')
    with (stage / 'predictions.csv').open() as stream:
        test = sorted((r['row_index'], r['true'], r['predicted']) for r in csv.DictReader(stream))
    with (stage / 'oof_predictions.csv').open() as stream:
        development = sorted((r['row_index'], r['true'], float(r['proba']) >= summary['threshold'])
                             for r in csv.DictReader(stream))
    payload = [read(stage / 'resolved_contract.json'), test, development]
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def collect_cascades(root, rows):
    by_path = {r['stage_dir']: r for r in rows}
    cascades = []
    for path in sorted(Path(root).resolve().rglob('aggregate_summary.json')):
        if '_legacy_runs' in path.parts:
            continue
        summary = read(path)
        if summary.get('mode') != 'staged':
            continue
        item = dict(run_dir=str(path.parent), aggregate_sha256=digest(path),
                    target=summary['stage2']['target'], gate_target=summary['stage1']['target'],
                    gate_metrics=summary['stage1']['metrics'], subtype_metrics=summary['stage2']['metrics'],
                    final_metrics=summary['cascade']['metrics'], negative_label=summary['cascade']['negative_label'],
                    training_cohort=summary['stage2_training_cohort'])
        try:
            gate = next(path.parent.glob('stage1/*/summary.json')).parent
            subtype = next(path.parent.glob('stage2/*/summary.json')).parent
            item.update(gate=by_path[str(gate)], subtype=by_path[str(subtype)],
                        gate_signature=routing_signature(gate), status='available')
            if not all(item[role].get(k) for role in ('gate', 'subtype') for k in
                       ('model_sha256', 'metadata_sha256', 'contract_sha256', 'data_sha256', 'patient_split_sha256')):
                raise ValueError('Incomplete model artifacts or cohort provenance')
        except (StopIteration, KeyError, ValueError, OSError) as exc:
            item.update(status='blocked', reason=str(exc))
        cascades.append(item)
    return cascades


def choose_pair(cascades, etiology_target, tolerance=0.01, gate_weight=0.0):
    if not math.isfinite(tolerance) or tolerance < 0 or not 0 <= gate_weight <= 1:
        raise ValueError('Invalid tolerance or gate weight')
    def score(c):
        final = c['final_metrics'].get('average_precision')
        gate = c['gate_metrics'].get('average_precision')
        if any(not isinstance(v, (int, float)) or not math.isfinite(v) or not 0 <= v <= 1 for v in (final, gate)):
            raise ValueError('Missing/invalid final or gate AP: ' + c['run_dir'])
        return (1 - gate_weight) * final + gate_weight * gate
    eligible = [c for c in cascades if c['status'] == 'available' and
                c['target'] in (etiology_target, 'resistente_cefalosporina')]
    for target in (etiology_target, 'resistente_cefalosporina'):
        local = [c for c in eligible if c['target'] == target]
        for key in ('data_sha256', 'patient_split_sha256', 'target_contract'):
            if len({json.dumps(c['subtype'][key], sort_keys=True) for c in local}) > 1:
                raise ValueError('Incomparable cascade cohorts/contracts: ' + key)
    pairs = []
    for e, r in itertools.product([c for c in eligible if c['target'] == etiology_target],
                                  [c for c in eligible if c['target'] == 'resistente_cefalosporina']):
        if e['gate_signature'] != r['gate_signature']:
            continue
        if any(e['gate'][k] != r['gate'][k] for k in ('data_sha256', 'patient_split_sha256')):
            continue
        pairs.append(dict(etiology=e, resistance=r, score=(score(e) + score(r)) / 2,
                          feature_count=sum(c['n_model_features'] for c in (e['gate'], e['subtype'], r['subtype']))))
    if not pairs:
        raise ValueError('No compatible shared-gate pair; collect complete staged runs for both endpoints')
    best = max(p['score'] for p in pairs)
    winner = min((p for p in pairs if p['score'] >= best - tolerance),
                 key=lambda p: (p['feature_count'], -p['score'], p['etiology']['run_dir'], p['resistance']['run_dir']))
    return winner, [dict(etiology=p['etiology']['run_dir'], resistance=p['resistance']['run_dir'],
                        score=p['score'], feature_count=p['feature_count']) for p in pairs]
