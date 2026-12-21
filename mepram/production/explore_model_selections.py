"""Write transparent per-target/per-modality rankings without changing production selections."""
import argparse
import json
from pathlib import Path
import shutil


def domain(target):
    if target == "sepsis":
        return "01-SEPSIS"
    if target == "resistente_cefalosporina":
        return "03-RESISTANCE"
    return "02-ETIOLOGY"


def direct(row):
    metrics = row.get("holdout_metrics") or {}
    return {"modality": "direct", "target": row.get("target"), "model": row.get("model"),
            "stage_dir": row.get("stage_dir"), "cv_average_precision": row.get("cv_average_precision"),
            "holdout_average_precision": metrics.get("average_precision"), "holdout_metrics": metrics,
            "n_model_features": row.get("n_model_features"), "n_api_inputs": row.get("n_api_inputs"),
            "feature_selection": row.get("feature_selection"), "data_sha256": row.get("data_sha256"),
            "patient_split_sha256": row.get("patient_split_sha256")}


def staged(row):
    gate, subtype, final = row.get("gate") or {}, row.get("subtype") or {}, row.get("final_metrics") or {}
    return {"modality": "staged", "target": row.get("target"), "run_dir": row.get("run_dir"),
            "gate_target": row.get("gate_target"), "gate_stage_dir": gate.get("stage_dir"),
            "subtype_stage_dir": subtype.get("stage_dir"), "gate_model": gate.get("model"),
            "subtype_model": subtype.get("model"),
            "gate_average_precision": (row.get("gate_metrics") or {}).get("average_precision"),
            "subtype_average_precision": (row.get("subtype_metrics") or {}).get("average_precision"),
            "final_cascade_average_precision": final.get("average_precision"),
            "gate_metrics": row.get("gate_metrics") or {}, "subtype_metrics": row.get("subtype_metrics") or {},
            "final_metrics": final, "n_gate_features": gate.get("n_model_features"),
            "n_subtype_features": subtype.get("n_model_features"),
            "total_model_features": (gate.get("n_model_features") or 0) + (subtype.get("n_model_features") or 0),
            "status": row.get("status")}


def explore(inventory, output, top_n=1):
    if top_n < 1:
        raise ValueError("top_n must be positive")
    data = json.loads(Path(inventory).read_text())
    groups = {}
    excluded_multiclass = set()
    excluded_untyped = set()
    for row in data.get("candidates", []):
        if row.get("staged") or not row.get("target"):
            continue
        task_type = (row.get("target_contract") or {}).get("task_type")
        if task_type != "binary":
            (excluded_multiclass if task_type == "multiclass" else excluded_untyped).add(row["target"])
            continue
        groups.setdefault((domain(row["target"]), "direct", row["target"], None), []).append(direct(row))
    for row in data.get("cascades", []):
        if not row.get("target"):
            continue
        task_type = ((row.get("subtype") or {}).get("target_contract") or {}).get("task_type")
        if task_type != "binary":
            (excluded_multiclass if task_type == "multiclass" else excluded_untyped).add(row["target"])
            continue
        group = domain(row["target"])
        gate = row.get("gate_target") if group == "03-RESISTANCE" else None
        groups.setdefault((group, "staged", row["target"], gate), []).append(staged(row))
    valid_targets = {target for _, _, target, _ in groups}
    excluded_multiclass -= valid_targets
    excluded_untyped -= valid_targets
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    active = {(group, modality, target, gate) for group, modality, target, gate in groups}
    for group in ("01-SEPSIS", "02-ETIOLOGY", "03-RESISTANCE"):
        for modality in ("direct", "staged"):
            root = output / group / modality
            if not root.is_dir():
                continue
            active_targets = {
                target if gate is None else f"{target}__gate_{gate}"
                for g, m, target, gate in active if g == group and m == modality
            }
            for old_json in root.glob("*.json"):
                if old_json.stem not in active_targets:
                    old_json.unlink()
            for old_dir in root.iterdir():
                if old_dir.is_dir() and old_dir.name not in active_targets:
                    shutil.rmtree(old_dir)
    index = {"version": 1, "inventory": str(Path(inventory).resolve()), "targets": [],
             "excluded_targets": {
                 "multiclass": sorted(excluded_multiclass),
                 "missing_binary_contract": sorted(excluded_untyped),
             },
             "filter": "Only candidates with an explicit binary target contract are eligible. Multiclass targets are excluded before metric ranking."}
    shortlisted = []
    for (group, modality, target, gate_target), rows in sorted(groups.items()):
        if modality == "direct":
            key = lambda r: (-(r["holdout_average_precision"] if isinstance(r["holdout_average_precision"], (int, float)) else -1), -(r["cv_average_precision"] if isinstance(r["cv_average_precision"], (int, float)) else -1), r.get("n_model_features") or 10**9, r.get("stage_dir", ""))
            metric = "holdout_average_precision"
        else:
            key = lambda r: (-(r["final_cascade_average_precision"] if isinstance(r["final_cascade_average_precision"], (int, float)) else -1), -(r["subtype_average_precision"] if isinstance(r["subtype_average_precision"], (int, float)) else -1), r.get("total_model_features") or 10**9, r.get("run_dir", ""))
            metric = "final_cascade_average_precision"
        available_count = len(rows)
        rows = sorted(rows, key=key)[:top_n]
        shortlisted.append((group, modality, target, gate_target, rows))
        file_target = target if gate_target is None else f"{target}__gate_{gate_target}"
        path = output / group / modality / (file_target + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        target_root = path.parent / target
        target_root.mkdir(parents=True, exist_ok=True)
        # Remove only bundles produced by this explorer, so reruns do not leave
        # stale lower-ranked candidates beside the current shortlist. Resistance
        # staged rankings share a target directory, so clean only this gate's
        # bundles; otherwise processing the second gate removes the first one.
        for old in target_root.iterdir():
            gate_bundle = not gate_target or old.name.endswith(f"__gate_{gate_target}")
            if old.is_dir() and gate_bundle and len(old.name) >= 4 and old.name[:3].isdigit() and old.name[3] == "-":
                shutil.rmtree(old)
        payload = {"version": 1, "domain": group, "target": target, "modality": modality,
                   "gate_target": gate_target,
                   "ranking_metric": metric, "selection_status": "exploration_only",
                   "selection_rule": f"top_{top_n}_by_{metric}",
                   "note": "Only the best metric-ranked candidate(s) are retained for manual workflow comparison. Holdout results are reused and are not independent validation estimates.",
                   "available_candidate_count": available_count, "candidate_count": len(rows),
                   "candidates": [{"rank": i, **r} for i, r in enumerate(rows, 1)]}
        path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        # Each candidate gets a browsable bundle: metadata plus links to the
        # original training results (predictions, plots, fitted artifacts).
        for candidate in payload["candidates"]:
            bundle_name = f"{candidate['rank']:03d}-" + Path(candidate.get("stage_dir") or candidate.get("run_dir")).name
            # Resistance has one staged ranking per gate. Keep gate-specific
            # bundles separate; otherwise the second gate overwrites the
            # first because both rankings start at 001.
            if modality == "staged" and gate_target:
                bundle_name += f"__gate_{gate_target}"
            bundle = target_root / bundle_name
            bundle.mkdir(parents=True, exist_ok=True)
            (bundle / "model.json").write_text(json.dumps(candidate, indent=2, allow_nan=False) + "\n")
            result_dir = candidate.get("stage_dir") if modality == "direct" else candidate.get("run_dir")
            result_link = bundle / "results"
            if not result_link.exists():
                result_link.symlink_to(result_dir, target_is_directory=True)
            if modality == "staged":
                plot_dir = Path(result_dir) / "plots"
            else:
                stage_path = Path(result_dir)
                plot_dir = next((candidate_plot for candidate_plot in
                                 (stage_path / "plots", stage_path.parent / "plots", stage_path.parent.parent / "plots")
                                 if candidate_plot.is_dir()), None)
            plots_link = bundle / "plots"
            if plot_dir is not None and plot_dir.is_dir() and not plots_link.exists():
                plots_link.symlink_to(plot_dir, target_is_directory=True)
            if modality == "staged":
                for stage in ("stage1", "stage2"):
                    link = bundle / stage
                    link_target = Path(result_dir) / stage
                    if link_target.is_dir() and not link.exists():
                        link.symlink_to(link_target, target_is_directory=True)
        index["targets"].append({"domain": group, "modality": modality, "target": target,
                                 "gate_target": gate_target,
                                 "path": str(path.relative_to(output)),
                                 "available_candidate_count": available_count,
                                 "candidate_count": len(rows)})
    (output / "index.json").write_text(json.dumps(index, indent=2) + "\n")
    template = output / "curated_selection.template.json"
    # Keep an inspectable curation input containing only the shortlist. It is written only when
    # absent, so a user's manually curated copy is never overwritten by a
    # routine exploration rerun.
    if not template.exists():
        options = []
        gate_options = set()
        for group, modality, target, gate_target, rows in shortlisted:
            if group == "01-SEPSIS" and modality == "direct":
                role = "sepsis"
            elif group == "02-ETIOLOGY" and modality == "direct":
                role = "etiology"
            elif group == "03-RESISTANCE" and modality == "staged":
                role = "resistance"
            else:
                continue
            for candidate in sorted(rows, key=lambda r: (r.get("run_dir") or r.get("stage_dir") or "")):
                if role == "resistance":
                    gate_dir = candidate.get("gate_stage_dir")
                    if gate_dir and gate_dir not in gate_options:
                        options.append({"role": "gate", "target": gate_target,
                                        "modality": "direct", "stage_dir": gate_dir})
                        gate_options.add(gate_dir)
                entry = {"role": role, "target": candidate.get("target"),
                         "modality": modality}
                if role == "sepsis" or role == "etiology":
                    entry["stage_dir"] = candidate.get("stage_dir")
                else:
                    entry["gate_target"] = candidate.get("gate_target")
                    entry["run_dir"] = candidate.get("run_dir")
                options.append(entry)
        template.write_text(json.dumps({
            "version": 2,
            "note": "This template contains only the metric-selected shortlist produced by model exploration. Delete unwanted rows until exactly one row remains for sepsis, etiology and resistance. Keep a gate row only when it is independently needed; a staged cascade already contains its gate. Then copy this file to curated_selection.json. JSON comments are not supported; use _note fields if needed.",
            "candidates": options
        }, indent=2) + "\n")
    print(f"Wrote {len(index['targets'])} target/modality rankings under {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-n", type=int, default=1,
                        help="Number of best candidates retained per target and modality (default: 1)")
    args = parser.parse_args()
    if not args.inventory.is_file():
        parser.error("inventory does not exist")
    explore(args.inventory, args.output, args.top_n)
