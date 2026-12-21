"""Freeze one direct endpoint using development CV, never holdout scores."""
import argparse
import json
import math
from pathlib import Path
import os
import tempfile


def select(candidates, target, tolerance=0.0):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and nonnegative")
    rows = [r for r in candidates if r.get("target") == target and not r.get("staged")
            and r.get("cv_average_precision") is not None]
    if not rows:
        raise ValueError("No scored direct candidates for this target")
    for row in rows:
        score = row.get("cv_average_precision")
        if not isinstance(score, (int, float)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError(f"Missing/invalid development score: {row['stage_dir']}")
        if not all(row.get(key) for key in ("data_sha256", "target_contract", "patient_split_sha256", "cv_assignments_sha256", "model_sha256", "metadata_sha256", "contract_sha256")):
            raise ValueError(f"Incomplete reproducibility or model artifacts: {row['stage_dir']}")
        if not isinstance(row.get("n_model_features"), int) or row["n_model_features"] < 1:
            raise ValueError("Missing fitted feature count")
    for key in ("data_sha256", "target_contract", "patient_split_sha256", "cv_assignments_sha256"):
        if len({json.dumps(r[key], sort_keys=True) for r in rows}) != 1:
            raise ValueError(f"Candidates have different {key}; compare matching cohorts/folds separately")
    units = {r.get("feature_budget_unit", "transformed") for r in rows}
    if len(units) != 1:
        raise ValueError("Candidates use different feature budget units")
    if units == {"original"} and any(not r.get("feature_map_sha256") for r in rows):
        raise ValueError("Original-variable candidates require a fitted feature map")
    count_key = "n_original_features" if units == {"original"} else "n_model_features"
    if any(not isinstance(r.get(count_key), int) or r[count_key] < 1 for r in rows):
        raise ValueError("Missing original feature count")
    best = max(r["cv_average_precision"] for r in rows)
    eligible = [r for r in rows if r["cv_average_precision"] >= best - tolerance]
    winner = min(eligible, key=lambda r: (r[count_key], -r["cv_average_precision"], r["stage_dir"]))
    return {"version": 1, "selection_metric": "cv_average_precision", "tolerance": tolerance,
            "feature_budget_unit": next(iter(units)), "best_cv_average_precision": best, "candidate_count": len(rows), "selected": winner,
            "note": "Development selection after tuning; not an unbiased external validation estimate."}


def save_selection(output, result, overwrite=False):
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
                f"Selection differs from existing {output}. Use a new output path or "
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
    parser.add_argument("inventory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", required=True)
    parser.add_argument("--overwrite", action="store_true", help="Replace a different existing selection")
    parser.add_argument("--tolerance", type=float, default=0.0,
                        help="Absolute CV AP loss allowed in exchange for fewer model features")
    args = parser.parse_args()
    result = select(json.loads(args.inventory.read_text())["candidates"], args.target, args.tolerance)
    try:
        status = save_selection(args.output, result, args.overwrite)
    except FileExistsError as exc:
        parser.error(str(exc))
    print(f"Selection {status}: {args.output}")


if __name__ == "__main__":
    main()
