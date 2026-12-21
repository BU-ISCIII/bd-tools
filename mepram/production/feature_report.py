"""Report fitted features per candidate and intersections across candidates.

Accepts an inventory or one or more frozen selections. Does not refit models.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import os
import tempfile


def report(paths):
    records = {}
    for path in paths:
        payload = json.loads(Path(path).read_text())
        for row in payload.get('candidates', [payload.get('selected')]):
            if row is None:
                raise ValueError('Expected an inventory or frozen selection')
            records[row['stage_dir']] = row
    models = []
    for stage, row in sorted(records.items()):
        path = Path(stage) / 'resolved_contract.json'
        contract = json.loads(path.read_text()) if path.is_file() else {}
        models.append(dict(stage_dir=stage, target=row.get('target'), staged=row.get('staged'),
                           **{key: contract.get(key) for key in
                              ('original_features', 'transformed_features', 'input_features')}))
    shared = {}
    for key in ('original_features', 'transformed_features', 'input_features'):
        available = [set(m[key]) for m in models if m[key] is not None]
        counts = Counter(f for features in available for f in features)
        shared[key] = {
            'models_with_metadata': len(available), 'total_models': len(models),
            'intersection': sorted(set.intersection(*available)) if available and len(available) == len(models) else None,
            'union_of_available': sorted(counts),
            'frequency': dict(sorted(counts.items())),
        }
    return dict(version=1, models=models, shared=shared,
                note='Intersections describe fitted models; they are not a validated reduced model. '
                     'Missing metadata yields a null intersection. API inputs can exceed selected predictors. '
                     'Transformed feature names may have different encodings across models.')


def save_report(output, result, overwrite=False):
    output = Path(output)
    serialized = json.dumps(result, indent=2, allow_nan=False)
    if output.exists():
        try:
            if json.loads(output.read_text()) == result:
                return "unchanged"
        except (ValueError, UnicodeError):
            pass
        if not overwrite:
            raise FileExistsError(
                f"Feature report differs from existing {output}. Use a new output path or "
                "--overwrite (launcher default: OVERWRITE=true) to replace it."
            )
    output.parent.mkdir(parents=True, exist_ok=True)
    if not overwrite:
        with output.open("x") as stream:
            stream.write(serialized)
    else:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(serialized)
            os.replace(temporary, output)
        finally:
            if temporary is not None and temporary.exists():
                temporary.unlink()
    return "saved"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('inputs', nargs='+', type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--overwrite', action='store_true', help='Replace a different existing report')
    args = parser.parse_args()
    result = report(args.inputs)
    try:
        status = save_report(args.output, result, args.overwrite)
    except FileExistsError as exc:
        parser.error(str(exc))
    print(f'Feature report {status}: {args.output}')


if __name__ == '__main__':
    main()
