"""Multi-endpoint selection, original-variable rankings, reporting and export."""
import argparse
import csv
from html import escape
import hashlib
import json
import math
from pathlib import Path

from mepram.production.feature_report import save_report
from mepram.production.select_model import select, save_selection
from mepram.schema import SCHEMA_VERSION

# Color-blind-friendly target palette. Pale variants keep unselected cells
# visible without competing with selected target colors.
CANDIDATE_TARGET_COLORS = ('#0072B2', '#D55E00', '#009E73', '#CC79A7', '#E69F00')
CANDIDATE_TARGET_PALE = ('#D9ECF7', '#F7E0D2', '#D9F0E7', '#F0DCEB', '#F8EBCB')
OVERLAP_BAR_WIDTH = 88
OVERLAP_BAR_HEIGHT = 9
OVERLAP_BAR_TRACK = '#E5EAF0'
OVERLAP_BAR_FILL = '#243247'
# PNG text is rasterized separately from the SVG CSS. Keep it comfortably
# legible when the exported PNG is viewed at its native 2400px width.
PNG_TEXT_SCALE = 1.25


def _feature_column_layout(labels, width=1200, left=340):
    """Place gate and resistance columns closer together when both exist."""
    base_gap = min(175, (width - left - 150) / max(1, len(labels)))
    positions = [left + base_gap / 2]
    for i in range(1, len(labels)):
        gap = base_gap * 0.58 if {labels[i - 1], labels[i]} == {'gate', 'resistance'} else base_gap
        positions.append(positions[-1] + gap)
    # Keep the overlap column at the same horizontal distance as a normal
    # model column, even after compressing the gate/resistance pair.
    count_x = positions[-1] + base_gap
    return positions, count_x, base_gap


def _feature_color(label, index, selected):
    """Use related pinks for the resistance gate and subtype columns."""
    if label == 'gate':
        return '#A83E70' if selected else '#E5C0D3'
    if label == 'resistance':
        return '#CC79A7' if selected else '#F0DCEB'
    palette = CANDIDATE_TARGET_COLORS if selected else CANDIDATE_TARGET_PALE
    return palette[index % len(palette)]


def _feature_display_label(label):
    return 'Cefalosporin' if label == 'resistance' else label.title()


def _resistance_pair(labels):
    if 'gate' not in labels or 'resistance' not in labels:
        return None
    return labels.index('gate'), labels.index('resistance')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()



def selected_run_links(results, output, overwrite=False, create=True):
    """Expose complete training runs, including stage artifacts and run-level plots."""
    links = []
    for entry in results:
        stage = Path(entry['result']['selected']['stage_dir']).resolve()
        if not stage.is_dir():
            raise FileNotFoundError('Selected stage is missing: ' + str(stage))
        if stage.parent.name in ('stage1', 'stage2'):
            run = stage.parent.parent
        elif stage.name.startswith(('level1_', 'level2_', 'level3_', 'target_')):
            run = stage.parent
        else:
            run = stage
        destination = Path(output) / (entry['role'] + '_selected')
        if destination.is_symlink():
            if destination.resolve() == run:
                continue
            if not overwrite:
                raise FileExistsError('Selected run link differs; use --overwrite: ' + str(destination))
        elif destination.exists():
            raise FileExistsError('Refusing to replace a non-symlink: ' + str(destination))
        links.append((destination, run))
    if create:
        Path(output).mkdir(parents=True, exist_ok=True)
        for destination, run in links:
            if destination.is_symlink():
                destination.unlink()
            destination.symlink_to(run, target_is_directory=True)


def select_targets(inventory, output, tolerance, overwrite,
                   etiology_target='resultado_inf_gnbselected_binary', gate_weight=0.0):
    from mepram.production.staged_selection import choose_pair
    data = read(inventory)
    sepsis = select(data['candidates'], 'sepsis', tolerance)
    try:
        pair, comparisons = choose_pair(data.get('cascades', []), etiology_target, tolerance, gate_weight)
        selection_mode = 'shared_gate_cascades'
    except ValueError as exc:
        # A production plan may use a direct etiology endpoint while keeping
        # the resistance endpoint staged. In that layout the resistance
        # cascade supplies the shared gate; there is no etiology cascade pair
        # for choose_pair() to compare.
        direct = select(data['candidates'], etiology_target, tolerance)
        resistance = [c for c in data.get('cascades', [])
                      if c.get('status') == 'available'
                      and c.get('target') == 'resistente_cefalosporina']
        if not resistance:
            raise exc
        cascade = max(resistance, key=lambda c: (
            c['final_metrics'].get('average_precision', float('-inf')),
            -sum(c['subtype'].get('n_model_features') or 0 for _ in [0])))
        pair = {'etiology': {'subtype': direct['selected'],
                             'gate': cascade['gate']},
                'resistance': cascade,
                'score': direct.get('best_cv_average_precision', 0.),
                'feature_count': ((direct['selected'].get('n_model_features') or 0) +
                                  (cascade['gate'].get('n_model_features') or 0) +
                                  (cascade['subtype'].get('n_model_features') or 0))}
        comparisons = []
        selection_mode = 'direct_etiology_staged_resistance'
    results = []
    for role, group, result in [
        ('sepsis', 'sepsis', sepsis),
        ('gate', 'shared', {'selected': pair['etiology']['gate']}),
        ('etiology_subtype', 'etiology', {'selected': pair['etiology']['subtype']}),
        ('resistance_subtype', 'resistance', {'selected': pair['resistance']['subtype']})]:
        if role != 'sepsis':
            result.update(version=2, selection_metric='shared_gate_final_average_precision',
                          tolerance=tolerance, gate_weight=gate_weight, score=pair['score'],
                          candidate_count=len(comparisons), role=role)
        row = result['selected']
        path = output / (role + '_selected.json')
        results.append(dict(role=role, target=row['target'], group=group, status='selected',
                            selection=str(path.resolve()), result=result,
                            excluded=[]))
    selected_run_links(results, output, overwrite, create=False)
    for entry in results:
        path = Path(entry['selection'])
        save_selection(path, entry['result'], overwrite)
        entry['selection_sha256'] = digest(path)
    payload = dict(version=3, schema_version=SCHEMA_VERSION, inventory_sha256=digest(inventory), targets=results,
                   staged_selection=dict(score=pair['score'], gate_weight=gate_weight, tolerance=tolerance,
                       metric='mean((1 - gate_weight) * final_cascade_AP + gate_weight * gate_AP) across endpoints',
                       evaluation_partition='holdout_reused_for_selection',
                       selection_mode=selection_mode,
                       note='Final cascade AP is measured on the full endpoint cohort. Selection reuses holdout; independent validation remains necessary.',
                       gate_compatibility='Matching contracts and identical development/holdout routing; export verifies sample routing.',
                       etiology=pair['etiology'], resistance=pair['resistance'], comparisons=comparisons))
    save_report(output / 'target_selections.json', payload, overwrite)
    selected_run_links(results, output, overwrite)
    return payload


def select_curated(inventory, curated, output, overwrite):
    """Promote explicit human choices after validating them against inventory."""
    data = read(inventory)
    choices = read(curated)
    # The exploration template is intentionally a complete candidate list so
    # it can be curated by deleting rows. After copying it to
    # curated_selection.json, require exactly one row for each endpoint role
    # and convert it to the role-based structure used below. The gate is
    # optional when it is already embedded in a selected staged cascade.
    if 'candidates' in choices:
        rows = [row for row in choices['candidates'] if row.get('role')]
        by_role = {}
        for row in rows:
            role = row['role']
            if role in by_role:
                raise ValueError(
                    'Curated candidate list must contain exactly one row per role; '
                    f'multiple rows remain for {role}. Delete unwanted rows from {curated}.')
            by_role[role] = row
        required = {'sepsis', 'etiology', 'resistance'}
        missing = sorted(required - set(by_role))
        extra = sorted(set(by_role) - required)
        if missing or extra:
            detail = []
            if missing:
                detail.append('missing roles: ' + ', '.join(missing))
            if extra:
                detail.append('unknown roles: ' + ', '.join(extra))
            raise ValueError('Curated candidate list must contain one sepsis, etiology and resistance row (' + '; '.join(detail) + ')')
        choices = by_role
    candidates = {r['stage_dir']: r for r in data.get('candidates', [])}
    cascades = {r['run_dir']: r for r in data.get('cascades', []) if r.get('status') == 'available'}

    def candidate(stage_dir, allow_staged=False):
        if stage_dir not in candidates or (candidates[stage_dir].get('staged') and not allow_staged):
            raise ValueError('Curated direct stage_dir is not an inventory candidate: ' + str(stage_dir))
        return candidates[stage_dir]

    def get_cascade(run_dir, target):
        row = cascades.get(run_dir)
        if row is None or row.get('target') != target:
            raise ValueError('Curated staged run_dir is not an available inventory cascade for ' + target + ': ' + str(run_dir))
        return row

    sepsis = candidate(choices['sepsis']['stage_dir'])
    gate_choice = candidate(choices['gate']['stage_dir'], allow_staged=True) if choices.get('gate') else None
    selected = [('sepsis', 'sepsis', sepsis)]
    staged_rows = {}
    for role, key, target in [('etiology_subtype', 'etiology', choices['etiology']['target']),
                              ('resistance_subtype', 'resistance', choices['resistance']['target'])]:
        choice = choices[key]
        if choice.get('modality') == 'direct':
            row = candidate(choice['stage_dir'])
        elif choice.get('modality') == 'staged':
            staged_run = get_cascade(choice['run_dir'], target)
            row = staged_run['subtype']
            staged_rows[key] = staged_run
        else:
            raise ValueError('Curated modality must be direct or staged for ' + key)
        selected.append((role, 'etiology' if key == 'etiology' else 'resistance', row))
    if staged_rows and gate_choice is None:
        # A staged resistance/etiology selection already records the exact
        # gate used by that cascade. Infer it when no independent gate row was
        # curated, avoiding a redundant gate choice for direct etiology plus
        # staged resistance workflows.
        gate_choice = staged_rows[next(iter(staged_rows))]['gate']
    if staged_rows:
        for key, row in staged_rows.items():
            if row['gate']['stage_dir'] != gate_choice['stage_dir']:
                raise ValueError('Curated staged ' + key + ' does not use the curated shared gate')
    if gate_choice is None:
        raise ValueError('A gate is required when no staged cascade supplies one')
    results = []
    for role, group, row in selected:
        path = output / (role + '_selected.json')
        result = {'version': 3, 'selection_metric': 'manual_curated', 'tolerance': None,
                  'role': role, 'selected': row,
                  'note': 'Explicit manual curation validated against inventory; performance metrics are not independent validation estimates.'}
        results.append(dict(role=role, target=row['target'], group=group, status='selected',
                            selection=str(path.resolve()), result=result, excluded=[]))
    gate_path = output / 'gate_selected.json'
    gate_result = {'version': 3, 'selection_metric': 'manual_curated', 'tolerance': None,
                   'role': 'gate', 'selected': gate_choice,
                   'note': 'Explicit manual curation validated against inventory; performance metrics are not independent validation estimates.'}
    results.insert(1, dict(role='gate', target=gate_choice['target'], group='shared', status='selected',
                           selection=str(gate_path.resolve()), result=gate_result, excluded=[]))
    selected_run_links(results, output, overwrite, create=False)
    for entry in results:
        path = Path(entry['selection'])
        save_selection(path, entry['result'], overwrite)
        entry['selection_sha256'] = digest(path)
    payload = dict(version=3, inventory_sha256=digest(inventory), curated_sha256=digest(curated),
                   selection_mode='manual_curated', targets=results,
                   staged_selection={'metric': 'manual_curated', 'etiology': staged_rows.get('etiology', {}).get('run_dir'),
                                     'resistance': staged_rows.get('resistance', {}).get('run_dir')})
    save_report(output / 'target_selections.json', payload, overwrite)
    selected_run_links(results, output, overwrite)
    return payload


def rank_originals(stage, row, lineage, raw_columns):
    """Resolve names using the fitted encoder, never string-prefix guessing."""
    import joblib
    from mepram.production.feature_map import resolve_model_map
    for name, key in [('model.joblib', 'model_sha256'), ('resolved_contract.json', 'contract_sha256')]:
        if digest(stage / name) != row[key]:
            raise ValueError('Selected artifact changed: ' + str(stage / name))
    model = joblib.load(stage / 'model.joblib')
    preprocessor = model.pipeline.named_steps['preprocess']
    # Resolve to exact preprocessed inputs first, then follow audit lineage.
    inputs = list(preprocessor.numeric_columns) + list(preprocessor.categorical_columns)
    fitted = resolve_model_map(preprocessor, {name: [name] for name in inputs})
    importance_path = stage / 'feature_importance.csv'
    scores, evidence, unresolved = {}, {}, []
    with importance_path.open() as stream:
        importance_rows = list(csv.DictReader(stream))
    if not importance_rows:
        raise ValueError('No fitted feature ranking')
    for item in importance_rows:
        if item.get('source') != 'training_fitted_model':
            raise ValueError('Ranking is not marked training_fitted_model')
        value = float(item['importance'])
        if not math.isfinite(value) or value < 0:
            raise ValueError('Invalid feature importance')
        feature = item['feature']
        parents = fitted.get(feature, [])
        roots = sorted({root for parent in parents for root in lineage.get(parent, [])})
        if not roots or any(root not in raw_columns for root in roots):
            unresolved.append(dict(feature=feature, input_features=parents,
                                   audit_roots=roots, importance=value))
            continue
        for root in roots:
            scores[root] = scores.get(root, 0.) + value / len(roots)
            evidence.setdefault(root, []).append(dict(model_feature=feature, inputs=parents,
                importance=value, allocated_importance=value / len(roots), method=item['method'],
                original_features=roots))
    ranking = [dict(original_feature=name, importance=scores[name], evidence=evidence[name])
               for name in sorted(scores, key=lambda name: (-scores[name], name))]
    return dict(ranking=ranking, unresolved=unresolved,
                importance_sha256=digest(importance_path),
                methods=sorted({r['method'] for r in importance_rows}),
                mapping_status='audit-derived; clinical review required',
                top_features={str(n): [r['original_feature'] for r in ranking[:n]] for n in (10, 20, 30)},
                note='Rankings aggregate training-fitted importance, split equally across source dependencies. '
                     'Lists may contain fewer than N mapped variables and are provisional if unresolved features exist. '
                     'These are source field names, not verified questionnaire wording; reduced models require refitting.')


def features(index, mapping, audit, output, overwrite, plot_output=None):
    selections = read(index)
    lineage = read(mapping)['transformed_to_original']
    raw = {column for log in read(audit) if log.get('table_name', '').startswith('tbl_')
           for column in log.get('input_columns', [])}
    models = []
    for entry in selections['targets']:
        if entry['status'] != 'selected':
            continue
        row = entry['result']['selected']
        local = dict(role=entry.get('role', entry['target']), target=entry['target'], group=entry['group'], stage_dir=row['stage_dir'], cv_average_precision=row.get('cv_average_precision'), holdout_metrics=row['holdout_metrics'])
        try:
            local.update(rank_originals(Path(row['stage_dir']), row, lineage, raw), status='ranked')
        except (ValueError, KeyError, AttributeError, FileNotFoundError) as exc:
            local.update(status='blocked', reason=str(exc))
        models.append(local)
    shared = {}
    for n in (10, 20, 30):
        sets = [set(m['top_features'][str(n)]) for m in models if m['status'] == 'ranked']
        shared[str(n)] = dict(
            intersection=sorted(set.intersection(*sets)) if sets and len(sets) == len(models) else None,
            union=sorted(set.union(*sets)) if sets else [],
            union_count=len(set.union(*sets)) if sets else 0,
            model_count=len(models), ranked_count=len(sets),
            provisional=any(m.get('unresolved') or m['status'] != 'ranked' for m in models))
    result = dict(version=1, selections_sha256=digest(index), feature_map_sha256=digest(mapping),
                  audit_sha256=digest(audit), models=models, shared_top_features=shared)
    save_report(output, result, overwrite)
    candidates = dict(version=2, selections_sha256=digest(index),
        models=[{k: m[k] for k in ('role', 'target', 'status', 'top_features') if k in m} for m in models],
        unions=shared, note='Original-field candidate budgets; reduced models require refitting.')
    candidate_dir = output.parent
    plot_dir = Path(plot_output) if plot_output is not None else candidate_dir
    save_report(candidate_dir / 'candidate_features.json', candidates, overwrite)
    plot_candidate_feature_matrix(plot_dir / 'candidate_features_thresholds.svg', models, overwrite)
    result['staged_selection'] = selections.get('staged_selection')
    inputs = sorted({name for m in models for name in
                     read(Path(m['stage_dir']) / 'model_metadata.json')['input_features']})
    result['full_fitted_api_inputs'] = dict(count=len(inputs), features=inputs)
    save_report(candidate_dir / 'candidate_metrics.json', result, overwrite)
    return result


def plot_candidate_feature_matrix(path, models, overwrite):
    """Write a dependency-free SVG comparing feature membership at 10/20/30 budgets."""
    ranked = [m for m in models if m.get('status') == 'ranked']
    # Keep the shared gate beside resistance: they form one staged prediction
    # pipeline, whereas sepsis and etiology are independent endpoints.
    role_order = {'sepsis': 0, 'etiology_subtype': 1, 'gate': 2, 'resistance_subtype': 3}
    ranked.sort(key=lambda m: (role_order.get(m.get('role'), 99), str(m.get('role') or m.get('target') or 'model')))
    labels = [str(m.get('role') or m.get('target') or 'model').removesuffix('_subtype')
              for m in ranked]
    budgets = {}
    for n in (10, 20, 30):
        sets = [set(m.get('top_features', {}).get(str(n), [])) for m in ranked]
        counts = {name: sum(name in features for features in sets)
                  for features in sets for name in features}
        ordered = sorted(counts, key=lambda name: (-counts[name], name.casefold(), name))
        budgets[n] = (sets, counts, ordered)
    for n, (sets, counts, ordered) in budgets.items():
        plot_candidate_feature_budget(path.parent / f'candidate_features_top{n}', n,
                                      labels, sets, counts, ordered, overwrite)
    width, row_height, left = 1200, 22, 340
    section_gap = 38
    resistance_header_extra = 26 if _resistance_pair(labels) else 0
    section_heights = [38 + resistance_header_extra + max(1, len(budgets[n][2])) * row_height for n in (10, 20, 30)]
    height = 82 + sum(section_heights) + section_gap * 2 + 24
    column_x, count_x, column_gap = _feature_column_layout(labels, width, left)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Candidate feature overlap at top 10, 20 and 30</title>',
        '<desc id="desc">Three feature membership matrices compare candidate budgets across selected prediction models. Filled circles mark selected features.</desc>',
        '<style>text{font-family:Arial,sans-serif;fill:#243247}.title{font-size:34px;font-weight:700}.sub{font-size:19px;fill:#53647a}.head{font-size:20px;font-weight:700}.subhead{font-size:17px;font-weight:400;fill:#53647a}.group{font-size:22px;font-weight:700;fill:#174a66}.row{font-size:18px}.count{font-size:18px;font-weight:700}.grid{stroke:#e5eaf0;stroke-width:1}.section{font-size:22px;font-weight:700;fill:#174a66}</style>',
        '<rect width="100%" height="100%" fill="#fff"/>',
    ]
    parts.extend([
        '<text class="title" x="24" y="32">Candidate feature overlap across budgets</text>',
        '<text class="sub" x="24" y="54">Each section lists original fields in that budget’s union; filled circles mark model membership.</text>',
    ])
    y_cursor = 82
    for index, n in enumerate((10, 20, 30)):
        sets, counts, ordered = budgets[n]
        parts.append(f'<text class="section" x="24" y="{y_cursor + 16}">Top {n} per prediction · union: {len(counts)} distinct fields</text>')
        header_y = y_cursor + 38
        parts.append(f'<text class="head" x="24" y="{header_y}">Feature</text>')
        pair = _resistance_pair(labels)
        if pair:
            pair_x = (column_x[pair[0]] + column_x[pair[1]]) / 2
            parts.append(f'<text class="group" text-anchor="middle" x="{pair_x:.1f}" y="{header_y}">Resistance</text>')
        for i, label in enumerate(labels):
            x = column_x[i]
            if pair and i in pair:
                continue
            parts.append(f'<text class="head" text-anchor="middle" x="{x:.1f}" y="{header_y}">{escape(_feature_display_label(label))}</text>')
        if pair:
            for i in pair:
                parts.append(f'<text class="subhead" text-anchor="middle" x="{column_x[i]:.1f}" y="{header_y + 24}">{escape(_feature_display_label(labels[i]))}</text>')
        parts.append(f'<text class="head" text-anchor="middle" x="{count_x:.1f}" y="{header_y}">Overlap</text>')
        first_row = header_y + 28 + resistance_header_extra
        for row_i, name in enumerate(ordered):
            y = first_row + row_i * row_height
            parts.append(f'<line class="grid" x1="20" y1="{y + 7}" x2="{width - 20}" y2="{y + 7}"/>')
            parts.append(f'<text class="row" x="24" y="{y + 4}">{escape(name)}</text>')
            for i, featureset in enumerate(sets):
                color = _feature_color(labels[i], i, name in featureset)
                parts.append(f'<circle fill="{color}" cx="{column_x[i]:.1f}" cy="{y}" r="5"/>')
            bar_x = count_x - OVERLAP_BAR_WIDTH / 2
            filled_width = OVERLAP_BAR_WIDTH * counts[name] / max(1, len(labels))
            parts.append(f'<rect x="{bar_x:.1f}" y="{y - OVERLAP_BAR_HEIGHT / 2:.1f}" width="{OVERLAP_BAR_WIDTH}" height="{OVERLAP_BAR_HEIGHT}" rx="4.5" fill="{OVERLAP_BAR_TRACK}"/>')
            parts.append(f'<rect x="{bar_x:.1f}" y="{y - OVERLAP_BAR_HEIGHT / 2:.1f}" width="{filled_width:.1f}" height="{OVERLAP_BAR_HEIGHT}" rx="4.5" fill="{OVERLAP_BAR_FILL}"/>' if filled_width else '')
        y_cursor += section_heights[index] + section_gap
    parts.append('</svg>')
    text = '\n'.join(parts) + '\n'
    path = Path(path)
    if path.exists() and path.read_text() == text:
        print(f'Feature overlap plot unchanged: {path}')
    else:
        if path.exists() and not overwrite:
            raise FileExistsError(f'Plot differs; set OVERWRITE=true or choose a new output: {path}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        print(f'Feature overlap plot saved: {path}')
    png_path = path.with_suffix('.png')
    try:
        from PIL import Image, ImageDraw, ImageFont
        from io import BytesIO
    except ImportError as exc:
        raise RuntimeError('Pillow is required to save the candidate overlap PNG') from exc

    scale = 2
    # The larger raster fonts need more vertical breathing room than the SVG
    # coordinates. Keep the SVG unchanged and offset the PNG sections down.
    png_y_offset = 22
    image = Image.new('RGB', (width * scale, (height + png_y_offset) * scale), 'white')
    draw = ImageDraw.Draw(image)
    regular_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    bold_path = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    try:
        def font_size(points):
            return round(points * scale * PNG_TEXT_SCALE)

        title_font = ImageFont.truetype(bold_path, font_size(34))
        section_font = ImageFont.truetype(bold_path, font_size(22))
        head_font = ImageFont.truetype(bold_path, font_size(20))
        subhead_font = ImageFont.truetype(regular_path, font_size(17))
        row_font = ImageFont.truetype(regular_path, font_size(18))
        sub_font = ImageFont.truetype(regular_path, font_size(19))
    except OSError:
        title_font = section_font = head_font = subhead_font = row_font = sub_font = ImageFont.load_default()
    grid, ink, secondary = '#e5eaf0', '#243247', '#53647a'

    def draw_text(x, y, value, font, color=ink, anchor='la'):
        draw.text((int(x * scale), int(y * scale)), value, font=font, fill=color, anchor=anchor)

    draw_text(24, 18, 'Candidate feature overlap across budgets', title_font)
    draw_text(24, 60, 'Each section lists original fields in that budget’s union; filled circles mark model membership.', sub_font, secondary)
    y_cursor = 82 + png_y_offset
    for index, n in enumerate((10, 20, 30)):
        sets, counts, ordered = budgets[n]
        draw_text(24, y_cursor, f'Top {n} per prediction · union: {len(counts)} distinct fields', section_font, '#174a66')
        header_y = y_cursor + 22
        draw_text(24, header_y, 'Feature', head_font)
        pair = _resistance_pair(labels)
        if pair:
            pair_x = (column_x[pair[0]] + column_x[pair[1]]) / 2
            draw_text(pair_x, header_y, 'Resistance', section_font, '#174a66', 'mm')
        for i, label in enumerate(labels):
            x = column_x[i]
            if pair and i in pair:
                continue
            draw_text(x, header_y, _feature_display_label(label), head_font, ink, 'mm')
        if pair:
            for i in pair:
                draw_text(column_x[i], header_y + 24, _feature_display_label(labels[i]), subhead_font, secondary, 'mm')
        draw_text(count_x, header_y, 'Overlap', head_font, ink, 'mm')
        first_row = header_y + 27 + resistance_header_extra
        for row_i, name in enumerate(ordered):
            y = first_row + row_i * row_height
            draw.line((20 * scale, int((y + 7) * scale), (width - 20) * scale, int((y + 7) * scale)), fill=grid, width=scale)
            draw_text(24, y - 6, name, row_font)
            for i, featureset in enumerate(sets):
                x = int(column_x[i] * scale)
                cy = int(y * scale)
                radius = 5.5 * scale
                color = _feature_color(labels[i], i, name in featureset)
                draw.ellipse((x - radius, cy - radius, x + radius, cy + radius), fill=color)
            bar_left = int((count_x - OVERLAP_BAR_WIDTH / 2) * scale)
            bar_top = int((y - OVERLAP_BAR_HEIGHT / 2) * scale)
            bar_right = int((count_x + OVERLAP_BAR_WIDTH / 2) * scale)
            bar_bottom = int((y + OVERLAP_BAR_HEIGHT / 2) * scale)
            draw.rounded_rectangle((bar_left, bar_top, bar_right, bar_bottom), radius=4 * scale,
                                   fill=OVERLAP_BAR_TRACK)
            filled_width = OVERLAP_BAR_WIDTH * counts[name] / max(1, len(labels))
            if filled_width:
                draw.rounded_rectangle((bar_left, bar_top, int(bar_left + filled_width * scale), bar_bottom),
                                       radius=4 * scale, fill=OVERLAP_BAR_FILL)
        y_cursor += section_heights[index] + section_gap
    buffer = BytesIO()
    image.save(buffer, format='PNG', dpi=(180, 180), optimize=True)
    png_bytes = buffer.getvalue()
    if png_path.exists() and png_path.read_bytes() == png_bytes:
        print(f'Feature overlap plot unchanged: {png_path}')
        return
    if png_path.exists() and not overwrite:
        raise FileExistsError(f'PNG plot differs; set OVERWRITE=true or choose a new output: {png_path}')
    png_path.write_bytes(png_bytes)
    print(f'Feature overlap plot saved: {png_path}')


def plot_candidate_feature_budget(path, budget, labels, sets, counts, ordered, overwrite):
    """Save a separate feature-membership plot for one candidate budget."""
    from io import BytesIO
    from PIL import Image, ImageDraw, ImageFont

    width, row_height, top, left = 1200, 28, 145, 340
    resistance_header_extra = 26 if _resistance_pair(labels) else 0
    height = top + resistance_header_extra + max(1, len(ordered)) * row_height + 28
    column_x, count_x, column_gap = _feature_column_layout(labels, width, left)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        f'<title id="title">Top {budget} candidate feature overlap</title>',
        f'<desc id="desc">Feature membership matrix for the top {budget} candidate features in each selected prediction model.</desc>',
        '<style>text{font-family:Arial,sans-serif;fill:#243247}.title{font-size:34px;font-weight:700}.sub{font-size:19px;fill:#53647a}.head{font-size:20px;font-weight:700}.subhead{font-size:17px;font-weight:400;fill:#53647a}.group{font-size:22px;font-weight:700;fill:#174a66}.row{font-size:18px}.count{font-size:18px;font-weight:700}.grid{stroke:#e5eaf0;stroke-width:1}</style>',
        '<rect width="100%" height="100%" fill="#fff"/>',
        f'<text class="title" x="24" y="32">Top {budget} candidate feature overlap</text>',
        f'<text class="sub" x="24" y="54">Union: {len(counts)} distinct original fields. Filled circles mark membership in each prediction.</text>',
        f'<text class="head" x="24" y="{top - 16}">Feature</text>',
    ]
    pair = _resistance_pair(labels)
    if pair:
        pair_x = (column_x[pair[0]] + column_x[pair[1]]) / 2
        parts.append(f'<text class="group" text-anchor="middle" x="{pair_x:.1f}" y="{top - 16}">Resistance</text>')
    for i, label in enumerate(labels):
        x = column_x[i]
        if pair and i in pair:
            continue
        parts.append(f'<text class="head" text-anchor="middle" x="{x:.1f}" y="{top - 16}">{escape(_feature_display_label(label))}</text>')
    if pair:
        for i in pair:
            parts.append(f'<text class="subhead" text-anchor="middle" x="{column_x[i]:.1f}" y="{top + 8}">{escape(_feature_display_label(labels[i]))}</text>')
    parts.append(f'<text class="head" text-anchor="middle" x="{count_x:.1f}" y="{top - 16}">Overlap</text>')
    for row_i, name in enumerate(ordered):
        y = top + resistance_header_extra + row_i * row_height
        parts.append(f'<line class="grid" x1="20" y1="{y + 8}" x2="{width - 20}" y2="{y + 8}"/>')
        parts.append(f'<text class="row" x="24" y="{y + 4}">{escape(name)}</text>')
        for i, featureset in enumerate(sets):
            color = _feature_color(labels[i], i, name in featureset)
            parts.append(f'<circle fill="{color}" cx="{column_x[i]:.1f}" cy="{y}" r="5"/>')
        bar_x = count_x - OVERLAP_BAR_WIDTH / 2
        filled_width = OVERLAP_BAR_WIDTH * counts[name] / max(1, len(labels))
        parts.append(f'<rect x="{bar_x:.1f}" y="{y - OVERLAP_BAR_HEIGHT / 2:.1f}" width="{OVERLAP_BAR_WIDTH}" height="{OVERLAP_BAR_HEIGHT}" rx="4.5" fill="{OVERLAP_BAR_TRACK}"/>')
        parts.append(f'<rect x="{bar_x:.1f}" y="{y - OVERLAP_BAR_HEIGHT / 2:.1f}" width="{filled_width:.1f}" height="{OVERLAP_BAR_HEIGHT}" rx="4.5" fill="{OVERLAP_BAR_FILL}"/>' if filled_width else '')
    parts.append('</svg>')
    svg_path = Path(path).with_suffix('.svg')
    svg_text = '\n'.join(parts) + '\n'
    if svg_path.exists() and svg_path.read_text() == svg_text:
        print(f'Feature overlap plot unchanged: {svg_path}')
    elif svg_path.exists() and not overwrite:
        raise FileExistsError(f'SVG differs; set OVERWRITE=true or choose a new output: {svg_path}')
    else:
        svg_path.parent.mkdir(parents=True, exist_ok=True)
        svg_path.write_text(svg_text)
        print(f'Feature overlap plot saved: {svg_path}')

    scale = 2
    # Add room below the larger PNG title/subtitle before the table header.
    png_top = top + 28
    png_height = height + 28
    image = Image.new('RGB', (width * scale, png_height * scale), 'white')
    draw = ImageDraw.Draw(image)
    regular = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
    bold = '/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    try:
        def font_size(points):
            return round(points * scale * PNG_TEXT_SCALE)

        title_font = ImageFont.truetype(bold, font_size(34))
        head_font = ImageFont.truetype(bold, font_size(20))
        group_font = ImageFont.truetype(bold, font_size(22))
        subhead_font = ImageFont.truetype(regular, font_size(17))
        row_font = ImageFont.truetype(regular, font_size(18))
        sub_font = ImageFont.truetype(regular, font_size(19))
    except OSError:
        title_font = head_font = group_font = subhead_font = row_font = sub_font = ImageFont.load_default()
    grid, ink, secondary = '#e5eaf0', '#243247', '#53647a'

    def draw_text(x, y, value, font, color=ink, anchor='la'):
        draw.text((int(x * scale), int(y * scale)), value, font=font, fill=color, anchor=anchor)

    draw_text(24, 18, f'Top {budget} candidate feature overlap', title_font)
    draw_text(24, 60, f'Union: {len(counts)} distinct original fields. Filled circles mark membership in each prediction.', sub_font, secondary)
    pair = _resistance_pair(labels)
    if pair:
        pair_x = (column_x[pair[0]] + column_x[pair[1]]) / 2
        draw_text(pair_x, png_top - 28, 'Resistance', group_font, '#174a66', 'mm')
    draw_text(24, png_top - 28, 'Feature', head_font)
    for i, label in enumerate(labels):
        if pair and i in pair:
            continue
        draw_text(column_x[i], png_top - 28, _feature_display_label(label), head_font, ink, 'mm')
    if pair:
        for i in pair:
            draw_text(column_x[i], png_top - 2, _feature_display_label(labels[i]), subhead_font, secondary, 'mm')
    draw_text(count_x, png_top - 28, 'Overlap', head_font, ink, 'mm')
    for row_i, name in enumerate(ordered):
        y = png_top + resistance_header_extra + row_i * row_height
        draw.line((20 * scale, int((y + 8) * scale), (width - 20) * scale, int((y + 8) * scale)), fill=grid, width=scale)
        draw_text(24, y - 6, name, row_font)
        for i, featureset in enumerate(sets):
            x, cy = int(column_x[i] * scale), int(y * scale)
            radius = 5 * scale
            color = _feature_color(labels[i], i, name in featureset)
            draw.ellipse((x - radius, cy - radius, x + radius, cy + radius), fill=color)
        bar_left = int((count_x - OVERLAP_BAR_WIDTH / 2) * scale)
        bar_top = int((y - OVERLAP_BAR_HEIGHT / 2) * scale)
        bar_right = int((count_x + OVERLAP_BAR_WIDTH / 2) * scale)
        bar_bottom = int((y + OVERLAP_BAR_HEIGHT / 2) * scale)
        draw.rounded_rectangle((bar_left, bar_top, bar_right, bar_bottom), radius=4 * scale,
                               fill=OVERLAP_BAR_TRACK)
        filled_width = OVERLAP_BAR_WIDTH * counts[name] / max(1, len(labels))
        if filled_width:
            draw.rounded_rectangle((bar_left, bar_top, int(bar_left + filled_width * scale), bar_bottom),
                                   radius=4 * scale, fill=OVERLAP_BAR_FILL)
    png_path = Path(path).with_suffix('.png')
    buffer = BytesIO()
    image.save(buffer, format='PNG', dpi=(180, 180), optimize=True)
    png_bytes = buffer.getvalue()
    if png_path.exists() and png_path.read_bytes() == png_bytes:
        print(f'Feature overlap plot unchanged: {png_path}')
    elif png_path.exists() and not overwrite:
        raise FileExistsError(f'PNG differs; set OVERWRITE=true or choose a new output: {png_path}')
    else:
        png_path.write_bytes(png_bytes)
        print(f'Feature overlap plot saved: {png_path}')


def evaluation_report(index, feature_path, output, overwrite):
    selections, feature_data = read(index), read(feature_path)
    if feature_data['selections_sha256'] != digest(index):
        raise ValueError('Feature report is stale; rerun step 04')

    def cell(value):
        if value is None:
            return '—'
        if isinstance(value, float):
            return format(value, '.4f')
        if isinstance(value, (list, dict)):
            value = json.dumps(value, ensure_ascii=False, sort_keys=True)
        return str(value).replace('|', '&#124;').replace('\n', ' ')

    def table(headers, rows):
        return ['| ' + ' | '.join(headers) + ' |',
                '| ' + ' | '.join(['---'] * len(headers)) + ' |'] + [
                    '| ' + ' | '.join(cell(v) for v in row) + ' |' for row in rows]

    def names(values):
        return ', '.join('`' + cell(v) + '`' for v in sorted(set(values))) or '—'

    labels = {'sepsis': 'Sepsis', 'gate': 'Shared gate',
              'etiology_subtype': 'Etiology', 'resistance_subtype': 'Resistance'}
    staged = selections.get('staged_selection', {})
    models = []
    for entry in selections['targets']:
        role = entry.get('role', entry['target'])
        if entry['status'] != 'selected':
            raise ValueError('Cannot report final models: ' + role + ' is not selected')
        row = entry['result']['selected']; stage = Path(row['stage_dir'])
        artifacts = {}
        for filename, key in [('summary.json', 'summary_sha256'), ('resolved_contract.json', 'contract_sha256')]:
            if digest(stage / filename) != row[key]:
                raise ValueError('Selected artifact changed: ' + str(stage / filename))
            artifacts[filename] = read(stage / filename)
        summary, contract = artifacts['summary.json'], artifacts['resolved_contract.json']
        metrics = dict(row.get('holdout_metrics') or summary.get('metrics') or {})
        # Legacy sepsis summaries store metrics at the top level.
        for canonical, legacy in [('average_precision', 'pr_auc'), ('f1_macro', 'macro_f1'),
                                  ('precision_macro', 'precision'), ('recall_macro', 'recall'),
                                  ('roc_auc', 'roc_auc')]:
            if canonical not in metrics and legacy in summary:
                metrics[canonical] = summary[legacy]
        ranking = next(m for m in feature_data['models'] if m.get('role', m['target']) == role)
        models.append(dict(entry=entry, role=role, label=labels.get(role, role), row=row,
                           summary=summary, contract=contract, metrics=metrics, ranking=ranking))
    models.sort(key=lambda m: list(labels).index(m['role']) if m['role'] in labels else 99)
    lines = ['# Final model and feature selection', '',
             'Four fitted components: sepsis, one shared infection gate, etiology subtype and resistance subtype. '
             'Both subtype predictions use the shared gate.', '', '## Selected models', '']
    lines += table(['Component', 'Target', 'Estimator', 'Feature view', 'Fitted selection', 'Threshold', 'Model columns', 'Required inputs'], [
        [m['label'], m['row']['target'], m['row'].get('model') or m['contract'].get('model'),
         m['summary'].get('feature_view') or m['contract'].get('feature_view', {}).get('name'),
         m['row'].get('feature_selection'), m['summary'].get('threshold'),
         m['row'].get('n_model_features'), m['row'].get('n_api_inputs')] for m in models])
    lines += ['', '## Performance', '',
              'Final subtype metrics below include gate misses on the full endpoint holdout. '
              'Conditional subtype metrics describe only rows passed by the gate. '
              'CV AP for subtype components is conditional on their training cohort and is not final cascade AP.', '']
    metric_rows = []
    for m in models:
        role = m['role']; area = {'etiology_subtype': 'etiology', 'resistance_subtype': 'resistance'}.get(role)
        evaluations = [('Component holdout', m['metrics'])]
        if area and area in staged and 'final_metrics' in staged[area]:
            evaluations = [('Final cascade holdout', staged[area]['final_metrics']),
                           ('Conditional subtype holdout', m['metrics'])]
        for scope, metrics in evaluations:
            metric_rows.append([m['label'], scope, metrics.get('average_precision'), metrics.get('roc_auc'),
                                metrics.get('f1_macro'), metrics.get('precision_macro'), metrics.get('recall_macro'),
                                metrics.get('recall_class_1')])
    lines += table(['Component', 'Evaluation', 'AP', 'ROC AUC', 'Macro F1', 'Macro precision', 'Macro recall', 'Positive recall'], metric_rows)
    lines += ['', 'Sepsis is selected using development CV AP. Staged selection reuses holdout metrics; '
              'these are not independent validation estimates.', '']
    if staged:
        lines += ['Staged scoring: ' + staged['metric'] + '.', '',
                  'Selected pair score: **' + cell(staged['score']) + '**; gate weight: **' + cell(staged['gate_weight']) +
                  '**; tolerance: **' + cell(staged['tolerance']) + '**.', '']
    lines += ['### Fitted characteristics and source runs', '']
    for m in models:
        s, c = m['summary'], m['contract']
        lines += ['#### ' + m['label'], '', '**Selected stage:** `' + cell(m['row']['stage_dir']) + '`', '']
        lines += table(['Characteristic', 'Value'], [
            ['Classes (in prediction order)', s.get('classes')],
            ['Development CV AP', m['row'].get('cv_average_precision')],
            ['Fitted parameters', s.get('params') or c.get('fitted_model_params')],
            ['Calibration', s.get('calibration') or c.get('feature_policy', {}).get('calibration')],
            ['Missing-data policy', s.get('missing_data_policy') or (c.get('missing_data_policy') or {}).get('name')],
            ['Cross-validation folds', s.get('effective_cv_splits') or c.get('effective_cv_splits')],
            ['Threshold strategy', s.get('threshold_strategy')],
            ['Stage-2 training cohort', staged.get({'etiology_subtype': 'etiology', 'resistance_subtype': 'resistance'}.get(m['role']), {}).get('training_cohort')]])
        lines += ['', '<details><summary>All recorded component holdout metrics</summary>', '']
        lines += table(['Metric', 'Value'], sorted(m['metrics'].items()))
        lines += ['', '</details>', '']
    lines += ['## Selected feature candidates', '',
              'Ranked by aggregated fitted importance of each original source field. '
              'Top 10 is contained in top 20, which is contained in top 30. '
              'These candidate lists do not reduce the exported fitted models; reduced models require refitting. '
              'Importance scales can differ between estimators.', '']
    lines += table(['Component', 'Top 10 fields', 'Top 20 fields', 'Top 30 fields', 'Unresolved model features'], [
        [m['label'], *[len(m['ranking'].get('top_features', {}).get(str(n), [])) for n in (10, 20, 30)],
         len(m['ranking'].get('unresolved', []))] for m in models])
    for m in models:
        ranking = m['ranking']
        lines += ['', '### ' + m['label'] + ': feature names and budgets', '']
        if ranking['status'] != 'ranked':
            lines += ['Ranking unavailable: ' + ranking['reason']]
            continue
        lines += ['Importance method: ' + ', '.join(ranking['methods']) + '.', '',
                  'Each row shows the highest-importance model feature contributing to the original field. '
                  'Rank and budget membership use aggregated original-field importance; other variants remain in candidate_metrics.json.', '']
        rows = []
        for rank, item in enumerate(ranking['ranking'], 1):
            original = item['original_feature']
            budgets = [original in ranking['top_features'][str(n)] for n in (10, 20, 30)]
            if not any(budgets):
                continue
            evidence = item['evidence']
            primary = min(evidence, key=lambda e: (-e.get('allocated_importance', e.get('importance', 0)), e['model_feature']))
            rows.append([rank, '`' + cell(primary['model_feature']) + '`', '`' + cell(original) + '`',
                         primary.get('importance'), item['importance'],
                         *['✓' if member else '—' for member in budgets]])
        lines += table(['Rank', 'Most important model feature', 'Original name', 'Feature importance', 'Original-field total importance', 'Top 10', 'Top 20', 'Top 30'], rows)
        if ranking['unresolved']:
            lines += ['', '<details><summary>Unresolved mappings — budget counts are provisional</summary>', '']
            lines += table(['Model feature', 'Input names', 'Unverified source names', 'Importance'], [
                [u['feature'], names(u['input_features']), names(u['audit_roots']), u['importance']]
                for u in ranking['unresolved']])
            lines += ['', '</details>']
    lines += ['', '## Union across all four models', '',
              'Distinct original source fields needed by each candidate budget. These are source fields, '
              'not verified clinical questions or the full fitted API input contract.', '']
    lines += table(['Budget per model', 'Distinct original fields', 'Provisional', 'Original names'], [
        ['Top ' + n, len(shared['union']), shared['provisional'], names(shared['union'])]
        for n, shared in feature_data['shared_top_features'].items()])
    lines += ['', 'See `candidate_metrics.json` for full importance allocation and lineage evidence, '
              'and `candidate_features.json` for machine-readable budget lists.', '']
    text = '\n'.join(lines)
    if output.exists() and output.read_text() == text:
        return
    if output.exists() and not overwrite:
        raise FileExistsError('Report differs; set OVERWRITE=true or choose a new output')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(text)


def export_targets(index, output, sample, image, audit=None, feature_map=None, reference_database=None):
    from mepram.production.release import build_release
    build_release(index, output, sample, image, audit=audit, feature_map=feature_map, reference_database=reference_database)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['select', 'features', 'report', 'export'])
    parser.add_argument('--inventory', type=Path)
    parser.add_argument('--curated', type=Path, help='Explicit manual selection manifest')
    parser.add_argument('--selections', type=Path)
    parser.add_argument('--feature-map', type=Path)
    parser.add_argument('--audit', type=Path)
    parser.add_argument('--features', type=Path)
    parser.add_argument('--plot-output', type=Path, help='Directory for generated SVG and PNG feature plots')
    parser.add_argument('--sample', type=Path)
    parser.add_argument('--runtime-image', type=Path)
    parser.add_argument('--reference-database', type=Path, help='Source SQLite for lookup vocabularies and clinical adapter parity checks; never bundled')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--tolerance', type=float, default=0.01)
    parser.add_argument('--etiology-target', default='resultado_inf_gnbselected_binary')
    parser.add_argument('--gate-weight', type=float, default=0.0)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    required = {'select': ['inventory'], 'features': ['selections', 'feature_map', 'audit'],
                'report': ['selections', 'features'], 'export': ['selections', 'sample', 'runtime_image']}[args.action]
    for name in required:
        if getattr(args, name) is None:
            parser.error('Required: --' + name.replace('_', '-'))
    if args.action == 'select':
        if args.curated is not None:
            select_curated(args.inventory, args.curated, args.output, args.overwrite)
        else:
            select_targets(args.inventory, args.output, args.tolerance, args.overwrite, args.etiology_target, args.gate_weight)
    elif args.action == 'features':
        features(args.selections, args.feature_map, args.audit, args.output, args.overwrite, args.plot_output)
    elif args.action == 'report':
        evaluation_report(args.selections, args.features, args.output, args.overwrite)
    else:
        export_targets(args.selections, args.output, args.sample, args.runtime_image, args.audit, args.feature_map, args.reference_database)
    print(args.action + ' complete: ' + str(args.output))


if __name__ == '__main__':
    main()
