"""Export validation-ranked benchmark configurations as an auditable full-training manifest.

Selection uses validation average precision; test metrics are neither required
nor exported. Multiclass targets use macro one-vs-rest average precision.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import yaml


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export_manifest(
    *,
    results_path: Path,
    benchmark_config: Path,
    output_path: Path,
    overwrite: bool = False,
    top_n: int = 3,
) -> dict:
    results_path = results_path.resolve()
    benchmark_config = benchmark_config.resolve()
    config_hash = _sha256(benchmark_config)
    with results_path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise ValueError(f"No validation model rows in {results_path}")

    if top_n < 1:
        raise ValueError("top_n must be positive")
    config = yaml.safe_load(benchmark_config.read_text())
    expected_targets = {t["name"] for t in config.get("targets", [])}
    groups = {}
    for row in rows:
        if row.get("config_sha256") != config_hash or row["model"].startswith("dummy"):
            continue
        task = row.get("task_type") or "binary"
        metric = "average_precision" if task == "binary" else "average_precision_ovr_macro"
        try:
            score = float(row.get(f"validation_{metric}", ""))
        except (ValueError, TypeError):
            continue
        if math.isfinite(score):
            groups.setdefault(row["target"], []).append((score, row, task, metric))
    missing = expected_targets - set(groups)
    if missing:
        raise ValueError(f"No valid validation results for targets: {sorted(missing)}")
    runs = {}
    for target, candidates in sorted(groups.items()):
        ordered = sorted(candidates, key=lambda x: (-x[0], x[1]["job_slug"]))
        unique = {item[1]["job_slug"]: item for item in reversed(ordered)}
        ordered = sorted(unique.values(), key=lambda x: (-x[0], x[1]["job_slug"]))
        count = top_n
        if len(ordered) < count:
            raise ValueError(f"Need {count} completed configurations for {target}; found {len(ordered)}")
        for rank, (score, winner, task, metric) in enumerate(ordered[:count], 1):
            stage = target if rank == 1 else f"{target}_top{rank}"
            summary_path = results_path.parent.parent / "jobs" / winner["job_slug"] / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            if summary.get("status") != "completed":
                raise ValueError(f"Benchmark job is not completed: {summary_path}")
            scope = ("sepsis" if target == "sepsis" else
                     "resistance" if target.startswith("resisten") else "etiology")
            runs[stage] = {
                "training_workflow": "modelling", "scope": scope,
                "training_overrides": {"feature_selection": "shap_rfecv",
                                       "min_features_to_select": 1},
                "target": target, "task_type": task, "selection_rank": rank,
                "job_slug": winner["job_slug"], "model": winner["model"],
                "feature_policy": winner["feature_policy"],
                "feature_view": winner["feature_view"],
                "feature_set": winner["feature_set"],
                "missing_data_policy": winner["missing_data_policy"],
                "model_params": summary.get("tuning", {}).get("best_params") or {},
                "selection_metric": f"validation_{metric}", "selection_score": score,
                f"validation_{metric}": score,
                "source_summary": str(summary_path.resolve()),
            }
    if not runs:
        raise ValueError("No completed configurations with finite validation scores")
    manifest = {
        "version": 1,
        "training_mode": "benchmark_modelling",
        "selection_metric": "validation_average_precision (binary), validation_average_precision_ovr_macro (multiclass)",
        "top_n_per_target": top_n,
        "benchmark_config": str(benchmark_config),
        "benchmark_config_sha256": config_hash,
        "source_results": str(results_path),
        "source_results_sha256": _sha256(results_path),
        "notes": [
            "Only validation scores rank configurations; test evaluation is not required.",
            "Selected target contracts support direct training and configured staged Cartesian combinations with fresh pipelines and Optuna.",
            "Feature selection is fitted on training folds; benchmark fitted artifacts are not loaded.",
        ],
        "runs": runs,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists() and not overwrite:
        raise FileExistsError(f"Refusing to overwrite {output_path}")
    output_path.write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path,
                        help="Validation-only selected_models.csv from benchmark step _05")
    parser.add_argument("--benchmark-config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace an existing manifest at --output.")
    parser.add_argument("--top-n", type=int, default=3,
                        help="Export the top N configurations per target by validation average precision.")
    args = parser.parse_args()
    manifest = export_manifest(
        results_path=args.results,
        benchmark_config=args.benchmark_config,
        output_path=args.output,
        overwrite=args.overwrite,
        top_n=args.top_n,
    )
    for stage, run in manifest["runs"].items():
        print(f"{stage}: {run['job_slug']} (validation AP {run['selection_score']:.4f})")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
