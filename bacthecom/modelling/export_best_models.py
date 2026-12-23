#!/usr/bin/env python3
"""Export only the explicitly selected pooled training runs for evaluation."""
import argparse
import json
import shutil
from pathlib import Path


COPY_FILES = ("summary.json", "run_config.json", "metrics.json", "class_balance.json")


def _source_path(entry, manifest_path, training_dir):
    value = entry.get("run_dir") or entry.get("path") or entry.get("run")
    if not value:
        raise ValueError("Every selected model needs run_dir (or run)")
    path = Path(value)
    if not path.is_absolute():
        path = (manifest_path.parent / path).resolve()
    if not path.exists() and entry.get("run"):
        path = (training_dir / entry["run"]).resolve()
    return path


def _copy_tree(source, destination):
    if source.is_dir():
        for path in source.rglob("*"):
            relative = path.relative_to(source)
            target = destination / relative
            if path.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)


def export(manifest_path, destination):
    manifest_path = manifest_path.resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    training_dir = Path(manifest.get("training_dir", "01-training"))
    if not training_dir.is_absolute():
        training_dir = (manifest_path.parent / training_dir).resolve()
    selected = manifest.get("selected_models", manifest.get("models", []))
    expected = manifest.get("expected_model_count", 3)
    if len(selected) != expected:
        raise ValueError(f"Manifest must select exactly {expected} models; found {len(selected)}")
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    exported, targets = [], set()
    for entry in selected:
        cohort = str(entry.get("cohort", "")).casefold()
        if cohort not in {"all", "cohort", "pooled"}:
            raise ValueError(f"Refusing to export non-pooled run {entry!r}; hospital runs stay in 04-TRAINING")
        target = entry.get("target")
        if not target or target in targets:
            raise ValueError(f"Targets must be unique; invalid or repeated target: {target!r}")
        targets.add(target)
        source = _source_path(entry, manifest_path, training_dir)
        model = source / "full_model.joblib"
        if not model.is_file():
            raise FileNotFoundError(f"Selected pooled run is missing {model}")
        out = destination / f"all__{target}"
        out.mkdir(parents=True, exist_ok=True)
        shutil.copy2(model, out / "model.joblib")
        for filename in ("summary.json", "run_config.json", "class_balance.json"):
            if (source / filename).is_file():
                shutil.copy2(source / filename, out / filename)
        if (source / "plots" / "metrics.json").is_file():
            shutil.copy2(source / "plots" / "metrics.json", out / "metrics.json")
        _copy_tree(source / "predictions", out / "predictions")
        _copy_tree(source / "plots", out / "plots")
        metadata = dict(entry)
        metadata.update({"cohort": "all", "source_run": str(source), "artifact": "model.joblib"})
        (out / "evaluation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        exported.append({"target": target, "cohort": "all", "run": entry.get("run", source.name), "path": str(out)})
    (destination / "export_manifest.json").write_text(json.dumps({
        "schema_version": 2, "source_manifest": str(manifest_path),
        "export_scope": "pooled_all_cohort_only", "exported_model_count": len(exported), "models": exported,
    }, indent=2) + "\n", encoding="utf-8")
    return exported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Editable pooled-model selection manifest")
    parser.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args()
    exported = export(args.manifest, args.destination)
    print(f"Exported {len(exported)} pooled models to {args.destination.resolve()}")


if __name__ == "__main__":
    main()


