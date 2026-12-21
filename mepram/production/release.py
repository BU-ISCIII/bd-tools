"""Build a relocatable inference release with source, models and a pinned runtime."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from importlib.metadata import distributions

from .export_model import export, sha256
from mepram.schema import SCHEMA_VERSION, canonical_manifest_role

PREDICT = '''"""Import Predictor in your API, or run: python predict.py TARGET INPUT.csv OUTPUT.json."""
import json
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "source"))
import joblib
import pandas as pd

class Predictor:
    def __init__(self, target):
        release = json.loads((ROOT / "release.json").read_text())
        if target not in release["targets"]:
            raise ValueError("Unknown target: " + target)
        folder = ROOT / "models" / target
        self.metadata = json.loads((folder / "model_metadata.json").read_text())
        self.model = joblib.load(folder / "model.joblib")
        self.metadata["release_target"] = target
        cascade = release.get("cascades", {}).get(target)
        if cascade:
            from mepram.modelling.prediction_models import CascadeModel
            gate_folder = ROOT / "models" / cascade["gate_target"]
            gate = joblib.load(gate_folder / "model.joblib")
            self.model = CascadeModel(gate, self.model, cascade["negative_label"])
            gate_metadata = json.loads((gate_folder / "model_metadata.json").read_text())
            self.metadata["input_features"] = sorted(set(self.metadata["input_features"]) | set(gate_metadata["input_features"]))

    def predict(self, records, recode_numeric=False, input_kind="analytical"):
        from mepram.production.input_adapter import InputAdapter
        frame = InputAdapter(ROOT, self.metadata['release_target']).prepare(records, recode=recode_numeric, input_kind=input_kind)
        missing = sorted(set(self.metadata["input_features"]) - set(frame.columns))
        if missing:
            raise ValueError("Missing required predictor columns: " + ", ".join(missing))
        if frame.empty:
            raise ValueError("At least one record is required")
        return {"classes": self.metadata["classes"],
                "labels": self.model.predict(frame).tolist(),
                "probabilities": self.model.predict_proba(frame).tolist()}

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument('--input-kind', choices=['clinical','analytical'], default='analytical')
    args = parser.parse_args()
    frame = pd.read_json(args.input) if args.input.suffix.lower() == '.json' else pd.read_csv(args.input)
    result = Predictor(args.target).predict(frame, input_kind=args.input_kind)
    args.output.write_text(json.dumps(result, allow_nan=False))
'''
RUN = '''#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if ! command -v singularity >/dev/null 2>&1 && type module >/dev/null 2>&1; then
    module load singularity
fi
# Input/output paths are relative to the caller; bind that directory for access.
exec singularity exec --cleanenv --bind "$ROOT:/release:ro" --bind "$PWD:/work" \\
    --pwd /work --env PYTHONPATH=/release/source \\
    "$ROOT/runtime.sif" python3 /release/predict.py "$@"
'''


def build_release(selections, output, sample, image, audit=None, feature_map=None, reference_database=None):
    selections, output, sample, image = map(lambda p: Path(p).resolve(), (selections, output, sample, image))
    if output.exists():
        raise FileExistsError('Release already exists; choose a new OUTPUT: ' + str(output))
    if not image.is_file():
        raise FileNotFoundError('Training runtime image is required: ' + str(image))
    selection_index = json.loads(selections.read_text())
    entries = [e for e in selection_index['targets'] if e['status'] == 'selected']
    staged = selection_index.get('staged_selection')
    if staged and len(entries) != 4:
        raise ValueError('Shared-gate export requires all four models')
    if not entries:
        raise ValueError('No selected endpoints')
    for entry in entries:
        if sha256(Path(entry['selection'])) != entry['selection_sha256']:
            raise ValueError('Selection changed: ' + entry['target'])
        if not entry['target'].replace('_', '').isalnum():
            raise ValueError('Unsafe target name')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        release = Path(temporary) / 'release'
        release.mkdir()
        # Only implementation/config files: never copy datasets, caches or fitted outputs.
        package = Path(__file__).resolve().parents[1]
        for path in package.rglob('*'):
            relative = path.relative_to(package)
            if not path.is_file() or any(part in {'__pycache__', 'tests', 'outputs', '.git'} for part in relative.parts):
                continue
            if path.suffix not in {'.py', '.yml', '.yaml', '.toml'}:
                if not (path.suffix == '.json' and 'config' in relative.parts):
                    continue
            destination = release / 'source' / 'mepram' / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)
        license_path = package.parent / 'LICENSE'
        if license_path.is_file():
            shutil.copy2(license_path, release / 'LICENSE')
        shutil.copy2(image, release / 'runtime.sif')
        (release / 'predict.py').write_text(PREDICT)
        (release / 'predict.sh').write_text(RUN)
        (release / 'predict.sh').chmod(0o755)
        (release / 'prepare_inputs.sh').write_text(RUN.replace('/release/predict.py', '/release/prepare_inputs.py'))
        (release / 'prepare_inputs.sh').chmod(0o755)
        installed = sorted({f"{d.metadata['Name']}=={d.version}" for d in distributions() if d.metadata['Name']})
        (release / 'requirements-snapshot.txt').write_text('\n'.join(installed) + '\n')
        targets = [e['target'] for e in entries]
        manifest = dict(version=2, schema_version=SCHEMA_VERSION, targets=targets,
                        target_roles={entry['role']: canonical_manifest_role(entry['role'])
                                      for entry in entries}, python=sys.version,
                        input_boundary='Preprocessed predictor records; see each model_metadata.json input_features.',
                        runtime_image_sha256=sha256(release / 'runtime.sif'))
        if staged:
            # A staged-selection manifest has existed in two forms: an old
            # run-directory string and the current rich cascade dictionary.
            # Direct etiology + staged resistance is valid and must not wrap
            # the direct etiology endpoint in a cascade at export time.
            gate_entry = next((e for e in entries if e.get('role') == 'gate'), None)
            default_gate = (gate_entry or {}).get('target')
            cascades = {}
            for area in ('etiology', 'resistance'):
                value = staged.get(area) if isinstance(staged, dict) else None
                if not value:
                    continue
                if isinstance(value, str):
                    aggregate = json.loads((Path(value) / 'aggregate_summary.json').read_text())
                    endpoint = aggregate['stage2']['target']
                    gate_target = aggregate['stage1']['target']
                    negative = aggregate['cascade']['negative_label']
                elif isinstance(value, dict) and value.get('run_dir'):
                    endpoint = value['target']
                    gate = value.get('gate') or {}
                    gate_target = value.get('gate_target') or gate.get('target') or default_gate
                    negative = value['negative_label']
                else:
                    # The direct-endpoint fallback stores ``subtype`` and
                    # ``gate`` selections, but no cascade model.
                    continue
                if not gate_target:
                    raise ValueError(f'Missing gate target for staged {area} selection')
                cascades[endpoint] = dict(gate_target=gate_target, negative_label=negative)
            if cascades:
                manifest['cascades'] = cascades
            manifest['selection_note'] = staged.get('note', staged.get('selection_mode', ''))
        evaluation = release / 'evaluation'
        evaluation.mkdir()
        shutil.copy2(selections, evaluation / selections.name)
        for name in ('candidate_features.json', 'candidate_metrics.json', 'selected_original_features.json', 'evaluation_report.md', 'inventory.json'):
            path = selections.parent.parent / name
            if path.is_file():
                if name in ('candidate_features.json', 'candidate_metrics.json', 'selected_original_features.json'):
                    if json.loads(path.read_text()).get('selections_sha256') != sha256(selections):
                        raise ValueError('Stale evaluation artifact: ' + name)
                shutil.copy2(path, evaluation / name)
        (release / 'release.json').write_text(json.dumps(manifest, indent=2))
        for entry in entries:
            export(entry['selection'], release / 'models' / entry['target'], sample)
        from .input_adapter import write_adapter
        write_adapter(release, entries, manifest.get('cascades', {}), sample, audit, feature_map, reference_database)
        comparison = selections.parent.parent / 'comparison'
        if (comparison / 'comparison.json').is_file():
            metadata = json.loads((comparison / 'comparison.json').read_text())
            if metadata['production_selections_sha256'] != sha256(selections):
                raise ValueError('Stale original-versus-production comparison')
            shutil.copytree(comparison, evaluation / 'comparison')
        if staged:
            from .staged_selection import routing_signature
            for area in ('etiology', 'resistance'):
                cascade = staged.get(area) if isinstance(staged, dict) else None
                if cascade is None:
                    continue
                if not isinstance(cascade, dict) or not cascade.get('run_dir'):
                    continue
                if sha256(Path(cascade['run_dir']) / 'aggregate_summary.json') != cascade['aggregate_sha256']:
                    raise ValueError('Cascade metrics changed since selection')
                if routing_signature(Path(cascade['gate']['stage_dir'])) != cascade['gate_signature']:
                    raise ValueError('Gate routing changed since selection')
        # Verify isolated inference using only the exported source; sample/predictions stay temporary.
        for target in targets:
            prediction = Path(temporary) / (target + '.json')
            subprocess.run([sys.executable, '-I', str(release / 'predict.py'), target,
                            str(sample), str(prediction)], cwd=temporary, check=True)
            import joblib
            import numpy as np
            import pandas as pd
            original = joblib.load(release / 'models' / target / 'model.joblib')
            if staged and target in manifest['cascades']:
                from mepram.modelling.prediction_models import CascadeModel
                cascade = next(staged[a] for a in ('etiology', 'resistance') if staged[a]['target'] == target)
                # Compare the shared-gate release against this subtype's original fitted gate.
                original_gate = joblib.load(Path(cascade['gate']['stage_dir']) / 'model.joblib')
                original = CascadeModel(original_gate, original, cascade['negative_label'])
            actual = json.loads(prediction.read_text())
            frame = pd.read_csv(sample)
            np.testing.assert_allclose(actual['probabilities'], original.predict_proba(frame))
            np.testing.assert_array_equal(actual['labels'], original.predict(frame))
        (release / 'README.md').write_text('''# Production prediction release

Copy this entire directory to the serving machine. No research workspace paths
are needed for prediction. Keep the files together.

## Predict

Install Singularity/Apptainer (the launcher uses the `singularity` command).
From a directory holding your input CSV, run:

```bash
/path/to/release/predict.sh TARGET input.csv predictions.json
```

The bundled runtime contains the Python/estimator dependencies. `source/mepram`
contains the exact source used for export. Within this runtime, your API can import
`Predictor` from `predict.py`, construct one instance per target and call
`predict(records)` with a list of dictionaries or a DataFrame. Reuse that instance
across requests. Outputs include labels, probabilities and their class order.
This release supplies the inference adapter, not an HTTP server.

## Input boundary

Each `models/TARGET/model_metadata.json` lists every required predictor column.
The fitted model includes model-stage preprocessing, imputation, encoding,
selection, calibration and thresholds. Numeric missing values may be supplied
as null where the fitted policy supports them; do not silently omit required columns.

## Original clinical input and preprocessing

When exported with a preprocessing audit and reference database, this release
accepts flat original clinical records in CSV or JSON. `input_contract.json`
contains the exact scalar fields, repeated-field groups, code lookup dictionaries,
frozen numeric recoding rules, and reference validation results. Start with the
blank `clinical_input_template.csv` or `.json`; these contain no patient records.

```bash
/path/to/release/prepare_inputs.sh TARGET original.csv inputs.csv
/path/to/release/predict.sh TARGET inputs.csv predictions.json
# Or use original CSV/JSON directly:
/path/to/release/predict.sh TARGET original.json predictions.json --input-kind clinical
# Already-derived predictor CSV:
/path/to/release/prepare_inputs.sh TARGET analytical.csv inputs.csv --input-kind analytical
```

Repeated fields use JSON arrays within CSV cells or native arrays in JSON records.
Within each group, arrays must have equal lengths and describe matching events:

- `sintoma`, `duracion_sintoma`.
- `microorganism_infec_prev`, `fecha_infeccion`.
- `antimicrobiano_previo`, `fecha_administracion_antib`, `dias_trat_antimicrobiano`.

History-derived features also require `fecha_ingreso_urgencias`. Supply all known
history records for the admission; `[]` explicitly means no history. Missing/null
history is rejected. Use original source codes or the decoded labels documented
in the packaged maps. Scalar coding (sex, comorbidity flags, etc.) must match the
source data. Lactate requires its original category text; it is not a continuous
concentration in this model. Optional recorded tachypnea/tachycardia/hypoxemia flags
preserve the training fallback when the underlying vital sign is missing.

These extra history dates, durations and symptom labels are necessary even when
not counted in the ranked original-variable union: that ranking is not a complete
input schema. The adapter reproduces training behavior, including its missing-value
semantics; it does not infer absent history from an omitted field.

Numeric cleaning, clinical flags and quartile recodes use frozen training audit
parameters. Incoming patients never determine new bins or outlier limits. Export
requires every derived predictor to match the existing analytical sample when
reconstructed from reference records. Only code vocabularies and transformation
parameters are packaged; patient rows/databases and patient-specific overrides
are not included. The copied research preprocessing source is reference code,
not a separate pipeline that must be rerun on each request.

Python APIs can use `Predictor.predict(records, input_kind="clinical")`; the
analytical input mode remains the default. Generic exports without reference
validation support analytical inputs only and reject clinical mode explicitly.

To inspect the fitted estimator matrix, use `prepare_inputs.sh TARGET original.csv
matrix.csv --transform-component COMPONENT`. Choose the gate or subtype component
for a cascade. This uses the saved preprocessing and feature-selection steps
without fitting. The matrix is for inspection; `predict.sh` applies those fitted
steps itself and expects clinical or analytical input as explicitly selected.

## Reproducibility

`runtime.sif` supplies the runtime; `requirements-snapshot.txt` is an inventory,
not a cross-platform installation lock. Per-model bundles retain selection,
contracts, provenance and artifact hashes. `checksums.json` covers release files.
The exporter tested inference in an isolated process using the packaged source and
compared predictions with the loaded model. Runtime image execution requires a
compatible host. Preserve this directory as an immutable versioned release.
''')
        checksums = {str(p.relative_to(release)): sha256(p) for p in release.rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts}
        for cache in release.rglob('__pycache__'):
            shutil.rmtree(cache)
        (release / 'checksums.json').write_text(json.dumps(checksums, indent=2))
        release.rename(output)
