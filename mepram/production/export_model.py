"""Package a selected endpoint and smoke-test predictions on supplied input rows."""
import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import shutil
import tempfile
import warnings
import platform

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def export(selection, output, sample):
    selection, output = Path(selection), Path(output).resolve()
    chosen = json.loads(selection.read_text())
    if chosen.get("selection_metric") not in {"cv_average_precision", "shared_gate_final_average_precision"}:
        raise ValueError("Expected a frozen evaluation selection")
    row = chosen["selected"]
    source = Path(row["stage_dir"])
    files = {"model.joblib": "model_sha256", "model_metadata.json": "metadata_sha256",
             "summary.json": "summary_sha256", "benchmark_provenance.json": "provenance_sha256",
             "resolved_contract.json": "contract_sha256"}
    if row.get("feature_map_sha256"):
        files["feature_map.json"] = "feature_map_sha256"
    for name, key in files.items():
        if not row.get(key) or sha256(source / name) != row[key]:
            raise ValueError(f"Artifact changed or missing since selection: {name}")
    metadata = json.loads((source / "model_metadata.json").read_text())
    if metadata.get("input_kind") != "raw_predictor_dataframe":
        raise ValueError("Export requires a fitted preprocessing + prediction wrapper")
    frame = pd.read_csv(sample)
    if frame.empty or not set(metadata["input_features"]).issubset(frame.columns):
        raise ValueError("Sample must contain rows with every required API input column")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            model = joblib.load(source / "model.joblib")
    except InconsistentVersionWarning as exc:
        raise ValueError(
            "Export requires the training runtime: this artifact uses scikit-learn "
            f"{exc.original_sklearn_version}, but the current runtime uses "
            f"{exc.current_sklearn_version}. Run 05-PRODUCTION/_05_export_model.sh with the training "
            "container or a matching Python environment; do not patch the fitted imputer."
        ) from exc
    probabilities, predictions = model.predict_proba(frame), model.predict(frame)
    if (probabilities.shape != (len(frame), len(metadata["classes"]))
            or not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or np.any(probabilities > 1) or not np.allclose(probabilities.sum(axis=1), 1)):
        raise ValueError("Invalid prediction probabilities")
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
        bundle = Path(temporary) / "bundle"
        bundle.mkdir()
        for name in files:
            shutil.copy2(source / name, bundle / name)
        shutil.copy2(selection, bundle / "selection.json")
        restored = joblib.load(bundle / "model.joblib")
        np.testing.assert_allclose(restored.predict_proba(frame), probabilities)
        np.testing.assert_array_equal(restored.predict(frame), predictions)
        packages = {}
        for package in ("numpy", "pandas", "scipy", "scikit-learn", "joblib", "catboost", "xgboost", "lightgbm", "shap", "probatus"):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                pass
        (bundle / "requirements-snapshot.txt").write_text("".join(f"{k}=={v}\n" for k, v in packages.items()))
        (bundle / "bundle.json").write_text(json.dumps({
            "version": 1, "target": row["target"], "required_inputs": metadata["input_features"],
            "classes": metadata["classes"], "threshold": metadata.get("threshold"),
            "smoke_test_rows": len(frame), "packages": packages,
            "python_version": platform.python_version(),
            "input_boundary": "Preprocessed predictor DataFrame matching model_metadata.json; source SQLite extraction, joins and clinical feature derivation are not included in model.joblib.",
            "files_sha256": {p.name: sha256(p) for p in bundle.iterdir()},
            "runtime": "Install the matching mepram source and compatible estimator packages; load model.joblib and call predict/predict_proba with a pandas DataFrame.",
            "note": "Exports the evaluated fitted model without refitting. Sample patient rows are not included."}, indent=2))
        bundle.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sample", type=Path, required=True, help="Trusted CSV input rows for export smoke test")
    args = parser.parse_args()
    export(args.selection, args.output, args.sample)


if __name__ == "__main__":
    main()
