#!/usr/bin/env python3
"""Export each report-selected model and its metadata for evaluation."""
import argparse
import csv
import json
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True)
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    report_dir, destination = args.report_dir.resolve(), args.destination.resolve()
    best_csv = report_dir / "best_models.csv"
    if not best_csv.is_file():
        raise SystemExit(f"Missing {best_csv}; run _03_collect_results.sh first")
    with best_csv.open(newline="", encoding="utf-8") as stream:
        best = list(csv.DictReader(stream))
    if not best:
        raise SystemExit(f"No best models listed in {best_csv}")
    destination.mkdir(parents=True, exist_ok=True)
    exported = []
    for row in best:
        source = Path(row["run_dir"]).resolve()
        model = source / "full_model.joblib"
        if not model.is_file():
            raise SystemExit(f"Best run is missing its model artifact: {model}")
        name = f"{row['cohort']}__{row['target']}"
        out = destination / name
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model, out / "model.joblib")
        for filename in ("summary.json", "run_config.json"):
            if (source / filename).is_file():
                shutil.copy2(source / filename, out / filename)
        predictions = source / "predictions"
        shap_dir = predictions / "shap"
        if shap_dir.is_dir():
            shutil.copytree(shap_dir, out / "predictions" / "shap", dirs_exist_ok=True)
        for filename in ("insample_predictions.csv", "insample_prediction.csv", "training_predictions.csv", "oof_predictions.csv", "cv_folds.csv"):
            artifact = predictions / filename
            if artifact.is_file():
                target = out / "predictions" / filename
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(artifact, target)
        trials = predictions / "trials.csv"
        if trials.is_file():
            shutil.copy2(trials, out / "trials.csv")
        metrics = source / "plots" / "metrics.json"
        if metrics.is_file():
            shutil.copy2(metrics, out / "metrics.json")
        plots = source / "plots"
        if plots.is_dir():
            shutil.copytree(plots, out / "plots", dirs_exist_ok=True)
        metadata = {k: row[k] for k in row}
        metadata["source_run"] = str(source)
        metadata["artifact"] = "model.joblib"
        (out / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        exported.append({"target": row["target"], "cohort": row["cohort"], "run": row["run"], "path": str(out)})
    (destination / "export_manifest.json").write_text(json.dumps({
        "source_report": str(report_dir), "exported_model_count": len(exported), "models": exported,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Exported {len(exported)} best models to {destination}")


if __name__ == "__main__":
    main()


