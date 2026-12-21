"""Read full-training outputs without loading models or modifying source runs."""
import argparse
import hashlib
import json
from pathlib import Path
from mepram.schema import SCHEMA_VERSION


def read(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def collect(root):
    root = Path(root).resolve()
    records = []
    for path in sorted(root.rglob("summary.json")):
        # Legacy/custom training outputs may be retained under the training
        # scope for audit, but evaluation is benchmark-only.
        if "_legacy_runs" in path.parts:
            continue
        stage = path.parent
        summary = read(path)
        if summary.get("skipped"):
            continue
        provenance = read(stage / "benchmark_provenance.json")
        contract = read(stage / "resolved_contract.json")
        split = next((parent / "processing/patient_split.csv" for parent in [stage, *stage.parents]
                      if (parent / "processing/patient_split.csv").is_file()
                      and (parent == root or root in parent.parents)), None)
        staged = bool(provenance.get("routing")) or any(part in {"stage1", "stage2"} for part in stage.parts)
        # Stage-2 OOF scores have different routed cohorts. They cannot rank cascades.
        records.append({
            "stage_dir": str(stage), "target": summary.get("target", contract.get("target", {}).get("name")),
            "model": summary.get("model"), "staged": staged,
            "cv_average_precision": provenance.get("cv_average_precision"),
            "data_sha256": provenance.get("data_sha256"),
            "target_contract": contract.get("target"),
            "holdout_metrics": summary.get("metrics", {}),
            "feature_budget": contract.get("training_overrides", {}).get("max_features"),
            "feature_selection": contract.get("feature_set", {}).get("strategy"),
            "n_model_features": len(contract["transformed_features"]) if "transformed_features" in contract else None,
            "n_original_features": len(contract["original_features"]) if "original_features" in contract else None,
            "feature_budget_unit": contract.get("feature_budget_unit", "transformed"),
            "feature_map_sha256": digest(stage / "feature_map.json"),
            "n_api_inputs": len(contract["input_features"]) if "input_features" in contract else None,
            "patient_split_sha256": digest(split) if split else None,
            "cv_assignments_sha256": digest(stage / "cv_assignments.csv"),
            "summary_sha256": digest(path),
            "provenance_sha256": digest(stage / "benchmark_provenance.json"),
            "contract_sha256": digest(stage / "resolved_contract.json"),
            "model_sha256": digest(stage / "model.joblib"),
            "metadata_sha256": digest(stage / "model_metadata.json"),
        })
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not args.root.is_dir():
        parser.error("root must be an existing training directory")
    from .staged_selection import collect_cascades
    records = collect(args.root)
    if not records:
        parser.error("No completed stage summaries found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"version": 3, "schema_version": SCHEMA_VERSION,
                                       "candidates": records,
                                       "cascades": collect_cascades(args.root, records)},
                                      indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
