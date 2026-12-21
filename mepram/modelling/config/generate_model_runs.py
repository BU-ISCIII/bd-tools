#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import stat
import sys
from pathlib import Path
from typing import Any
import textwrap

import yaml


SCOPES = ("sepsis", "etiology", "resistance")
BENCHMARK_STAGES = {
    "sepsis": "sepsis",
    "sepsis_top2": "sepsis",
    "sepsis_top3": "sepsis",
    "etiology_gate": "etiology",
    "etiology_subtype": "etiology",
    "resistance": "resistance",
}
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class ConfigError(ValueError):
    pass


def parse_args():
    p = argparse.ArgumentParser(
        description="Generate MEPRAM Slurm jobs from benchmark winners or custom JSON/YAML runs."
    )
    p.add_argument(
        "--config",
        type=Path,
        default=Path("model_runs.json"),
    )
    p.add_argument(
        "--workspace-root",
        type=Path,
        default=Path.cwd(),
    )
    p.add_argument(
        "--source", choices=("custom", "benchmark", "both"), default="custom",
        help="Custom strategies, benchmark full training, or both (default: custom).",
    )
    p.add_argument(
        "--benchmark-runs", type=Path,
        default=Path(__file__).resolve().with_name("benchmark_model_runs.yml"),
        help="YAML exported by 02-ML_BENCHMARK/_07_export_model_runs.sh.",
    )
    p.add_argument(
        "--scope",
        choices=("all",) + SCOPES,
        default="all",
    )
    p.add_argument(
        "--input-data",
        type=Path,
    )
    p.add_argument(
        "--overwrite-generated",
        action="store_true",
    )
    p.add_argument(
        "--validate-only",
        action="store_true",
    )
    return p.parse_args()


def load_mapping(path: Path) -> dict:
    """Accept the existing JSON schema or the same schema written as YAML."""
    path = path.resolve()
    raw = path.read_text(encoding="utf-8")
    parsed = json.loads(raw) if path.suffix.lower() == ".json" else yaml.safe_load(raw)
    if not isinstance(parsed, dict):
        raise ConfigError(f"Configuration must be a mapping: {path}")
    return parsed


def q(v: Any) -> str:
    """Shell-quote a value using single quotes."""
    return "'" + str(v).replace("'", "'\"'\"'") + "'"


def executable(path: Path):
    path.chmod(
        path.stat().st_mode
        | stat.S_IXUSR
        | stat.S_IXGRP
        | stat.S_IXOTH
    )


def write(path: Path, text: str, overwrite: bool):
    if path.exists() and not overwrite:
        raise ConfigError(
            f"Generated file exists: {path}; use --overwrite-generated"
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def merge(defaults: dict, override: dict) -> dict:
    out = dict(defaults)
    out.update(override)

    out["slurm"] = {
        **defaults.get("slurm", {}),
        **override.get("slurm", {}),
    }

    return out


def mounted(host: Path, bind: Path, mnt: Path) -> Path:
    try:
        return mnt / host.resolve().relative_to(bind.resolve())
    except ValueError as e:
        raise ConfigError(
            f"{host} is outside bind path {bind}"
        ) from e


def columns(csv_path: Path) -> set[str]:
    with csv_path.open(newline="") as fh:
        try:
            return {
                x.strip().strip('"')
                for x in next(csv.reader(fh))
            }
        except StopIteration as e:
            raise ConfigError(
                f"Empty CSV: {csv_path}"
            ) from e


def required(scope: str, r: dict) -> set[str]:
    req = {r["weight_column"]}

    if scope == "sepsis":
        req.add(r["sepsis_target"])

    elif scope == "etiology":
        req |= {
            r["sepsis_target"],
            r["etiology_target"],
        }

    if not r.get("skip_l2_gate", False):
        req.add(r["etiology_gate_target"])
    else:
        req.add(r["resistance_target"])

    return req


def validate(scope: str, r: dict):
    name = r.get("name")

    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise ConfigError(
            f"Invalid run name: {name!r}"
        )

    if not isinstance(r.get("enabled", True), bool):
        raise ConfigError(
            f"{name}: enabled must be boolean"
        )

    if scope == "etiology":
        if r["etiology_stage2_mode"] not in {
            "auto",
            "binary",
            "multiclass",
        }:
            raise ConfigError(
                f"{name}: invalid etiology_stage2_mode"
            )

        recall = float(
            r.get("min_recall_gate", 0.0)
        )

        if not 0 <= recall <= 1:
            raise ConfigError(
                f"{name}: min_recall_gate must be 0..1"
            )

        focus = r.get("level2_focus", [])

        if (
            not isinstance(focus, list)
            or not all(
                isinstance(x, str) and x
                for x in focus
            )
        ):
            raise ConfigError(
                f"{name}: level2_focus must be a string list"
            )

    if scope == "resistance":
        if r["resistance_mode"] not in {
            "auto",
            "direct",
            "resistance_gate",
            "true_positive_only",
        }:
            raise ConfigError(
                f"{name}: invalid resistance_mode"
            )


def per_run_study_prefix(
    template: str,
    *,
    run: str,
    output: str,
    model_type: str,
) -> str:
    """
    Return a study prefix that cannot collide with
    another configured run.
    """

    values = {
        "run": run,
        "output": output,
        "model_type": model_type,
    }

    try:
        prefix = str(template).format(**values).strip()
    except KeyError as e:
        raise ConfigError(
            f"Unknown study_prefix placeholder: {e.args[0]}"
        ) from e

    if not prefix:
        raise ConfigError(
            f"{run}: study_prefix cannot be empty"
        )

    if (
        "{run}" not in str(template)
        and "{output}" not in str(template)
    ):
        prefix = f"{prefix}_{run}"

    return prefix


def per_run_optuna_database(
    template: str,
    *,
    run: str,
    output: str,
    model_type: str,
) -> Path:
    """
    Resolve an isolated SQLite database path for one
    generated run.

    Existing scope-level filenames such as
    ``optuna_studies/etiology_optuna.db`` are treated as
    directory/suffix defaults; the output name replaces
    the shared filename.

    Templates may explicitly use {run}, {output},
    or {model_type}.
    """

    raw_template = (
        str(template).strip()
        or "optuna_studies/{output}.db"
    )

    values = {
        "run": run,
        "output": output,
        "model_type": model_type,
    }

    try:
        if "{" in raw_template:
            resolved = Path(
                raw_template.format(**values)
            )
        else:
            configured = Path(raw_template)

            suffix = configured.suffix or ".db"

            parent = (
                configured.parent
                if str(configured.parent) != "."
                else Path("optuna_studies")
            )

            resolved = parent / f"{output}{suffix}"

    except KeyError as e:
        raise ConfigError(
            f"Unknown optuna_database placeholder: {e.args[0]}"
        ) from e

    if resolved.is_absolute() or ".." in resolved.parts:
        raise ConfigError(
            f"Invalid optuna_database: {resolved}"
        )

    return resolved


def command(
    scope: str,
    r: dict,
    input_mnt: Path,
    output_mnt: Path,
    storage: str,
) -> list[str]:

    c = [
        "python3",
        "-m",
        "mepram.modelling.cli",
        "-db",
        str(input_mnt),
        "-o",
        str(output_mnt),

        "--model-type",
        str(r["model_type"]),

        "--binary-trials",
        str(r["binary_trials"]),

        "--cv-splits",
        str(r["cv_splits"]),

        "--test-size",
        str(r["test_size"]),

        "--random-state",
        str(r["random_state"]),

        "--na-perc-limit",
        str(r["na_perc_limit"]),

        "--max-features",
        str(r["max_features"]),

        "--max-corr",
        str(r["max_corr"]),

        "--weight-column",
        str(r["weight_column"]),

        "--optuna-storage",
        storage,

        "--optuna-study-prefix",
        str(r["study_prefix"]),
    ]

    if scope == "sepsis":

        c += [
            "--sepsis-target",
            r["sepsis_target"],
            "--skip-level2",
            "--skip-level3",
        ]

    elif scope == "etiology":

        c += [
            "--etiology-target",
            r["etiology_target"],

            "--etiology-gate-target",
            r["etiology_gate_target"],

            "--etiology-stage2-mode",
            r["etiology_stage2_mode"],

            "--cef-target",
            r["resistance_target"],

            "--resistance-mode",
            r["resistance_mode"],

            "--skip-level1",
            "--skip-level3",
        ]

    else:

        c += [
            "--etiology-target",
            r["etiology_target"],

            "--etiology-gate-target",
            r["etiology_gate_target"],

            "--etiology-stage2-mode",
            r["etiology_stage2_mode"],

            "--cef-target",
            r["resistance_target"],

            "--resistance-mode",
            r["resistance_mode"],

            "--skip-level1",
            "--skip-level2",
        ]

    if r.get("skip_l2_gate", False):
        c += ["--skip-l2-gate"]

    if float(r.get("min_recall_gate", 0)) > 0:
        c += [
            "--set-gate-recall",
            str(r["min_recall_gate"]),
        ]

    if r.get("l2_gate_proba_as_feature", False):
        c += [
            "--l2-gate-proba-as-feature"
        ]

    if r.get("level2_focus", []):
        c += [
            "--level2-focus",
            *r["level2_focus"],
        ]

    if r.get("optuna_load_if_exists", True):
        c += [
            "--optuna-load-if-exists"
        ]

    if r.get("skip_rfecv", False):
        c += [
            "--skip-rfecv"
        ]

    if r.get("skip_optuna", False):
        c += [
            "--skip-optuna"
        ]

    return c


def sbatch(
    scope: str,
    r: dict,
    cmd: list[str],
    bind: Path,
    mnt: Path,
    image: Path,
    pwd: Path,
    bind_original: bool = False,
) -> str:

    s = r["slurm"]

    args = "\n".join(
        f"    {q(x)}"
        for x in cmd
    )
    original_bind = (
        f"    --bind {q(bind)}:{q(bind)} \\\n"
        if bind_original else ""
    )

    return f'''#!/bin/bash
#SBATCH --job-name={scope}_{r["name"]}
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time={s["time"]}
#SBATCH --ntasks={s["ntasks"]}
#SBATCH --cpus-per-task={s["cpus_per_task"]}
#SBATCH --mem={s["memory"]}
#SBATCH --partition={s["partition"]}

set -euo pipefail

mkdir -p logs

module load singularity

CMD=(
{args}
)

singularity exec \\
    --env SLURM_CPUS_PER_TASK="$SLURM_CPUS_PER_TASK" \\
    --env SLURM_JOB_ID="$SLURM_JOB_ID" \\
    --containall \\
    --bind {q(bind)}:{q(mnt)} \\
{original_bind}    --pwd {q(pwd)} \\
    {q(image)} \\
    "${{CMD[@]}}"
'''


def launcher(jobs: list[dict]) -> str:

    jf = "\n".join(
        f"  [{q(j['name'])}]={q(j['sbatch'])}"
        for j in jobs
    )

    od = "\n".join(
        f"  [{q(j['name'])}]={q(j['output'])}"
        for j in jobs
    )

    return f'''#!/bin/bash

set -euo pipefail

cd "$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"

declare -A JOB_FILES=(
{jf}
)

declare -A OUTPUT_DIRS=(
{od}
)

ONLY=""
OVERWRITE=false
DRY=false
LIST=false

while [[ $# -gt 0 ]]; do

    case "$1" in

        --only)
            ONLY="${{2:?--only requires NAME}}"
            shift 2
            ;;

        --overwrite-results)
            OVERWRITE=true
            shift
            ;;

        --dry-run)
            DRY=true
            shift
            ;;

        --list)
            LIST=true
            shift
            ;;

        -h|--help)
            echo "Usage: $0 [--only NAME] [--overwrite-results] [--dry-run] [--list]"
            exit 0
            ;;

        *)
            echo "Unknown option: $1" >&2
            exit 2
            ;;

    esac

done

if $LIST; then
    printf '%s\\n' "${{!JOB_FILES[@]}}" | sort
    exit 0
fi

if [[ -n "$ONLY" && -z "${{JOB_FILES[$ONLY]+x}}" ]]; then
    echo "Unknown run: $ONLY" >&2
    exit 2
fi

mapfile -t NAMES < <(
    printf '%s\\n' "${{!JOB_FILES[@]}}" | sort
)

submitted=0
skipped=0

for name in "${{NAMES[@]}}"; do

    [[ -z "$ONLY" || "$name" == "$ONLY" ]] || continue

    out="${{OUTPUT_DIRS[$name]}}"
    job="${{JOB_FILES[$name]}}"

    if [[ -e "$out" ]]; then

        if $OVERWRITE; then

            echo "OVERWRITE $name: rm -rf -- $out"

            $DRY || rm -rf -- "$out"

        else

            echo "SKIP $name: $out exists"

            skipped=$((skipped + 1))

            continue

        fi

    fi

    if $DRY; then
        echo "DRY RUN $name: sbatch $job"
    else
        echo "SUBMIT $name: sbatch $job"
        sbatch "$job"
    fi

    submitted=$((submitted + 1))

done

if $DRY; then
    echo "Planned: $submitted"
else
    echo "Submitted: $submitted"
fi
echo "Skipped: $skipped"
'''


def benchmark_run_name(selected: dict) -> str:
    """Give a selected refit a readable name retaining its complete job identity."""
    source_slug = selected["job_slug"]
    parts = source_slug.split("__")
    if len(parts) != 5:
        raise ConfigError(f"Invalid benchmark job slug: {source_slug!r}")
    target, model, view, feature_set, missing_policy = parts
    expected = {
        "target": target,
        "model": model,
        "feature_view": view,
        "feature_set": feature_set,
        "missing_data_policy": missing_policy,
    }
    for field, value in expected.items():
        if selected.get(field) != value:
            raise ConfigError(f"{source_slug}: {field} does not match the job slug")
    display_model = "calibrated_catboost" if model == "catboost_calibrated" else model
    name = "__".join((display_model, target, view, feature_set, missing_policy))
    if not NAME_RE.fullmatch(name):
        raise ConfigError(f"Invalid benchmark run name: {name!r}")
    return name


def benchmark_training_jobs(runs: dict, cfg: dict) -> list[dict]:
    """Keep direct endpoints and expand each configured gate/endpoint product.

    Gate selections are trained as part of staged endpoint jobs. They are not
    standalone clinical outputs for etiology or resistance, so do not generate
    full-refit gate-only jobs for those configured staged pairs.
    """
    jobs = []
    gate_targets_by_scope = {
        (pair["scope"], pair["gate_target"])
        for pair in cfg.get("benchmark_staged_pairs", [])
    }
    for stage, selected in runs.items():
        scope = selected.get("scope", BENCHMARK_STAGES.get(stage))
        if (scope, selected.get("target")) in gate_targets_by_scope:
            continue
        jobs.append({"stage": stage, "scope": scope, "selected": selected,
                     "name": benchmark_run_name(selected), "mode": "direct"})
    for pair in cfg.get("benchmark_staged_pairs", []):
        if pair["scope"] not in {"etiology", "resistance"}:
            raise ConfigError(f"Invalid staged benchmark scope: {pair['scope']!r}")
        gate_choices = [(key, run) for key, run in runs.items()
                        if run["target"] == pair["gate_target"]]
        endpoint_choices = [(key, run) for key, run in runs.items()
                            if run["target"] == pair["target"]]
        if not gate_choices or not endpoint_choices:
            raise ConfigError(f"Missing benchmark selections for staged pair: {pair}")
        if any(run.get("task_type", "binary") != "binary" for _, run in gate_choices):
            raise ConfigError(f"Gate must be binary: {pair['gate_target']}")
        for gate_stage, gate in gate_choices:
            for stage, selected in endpoint_choices:
                identity = gate["job_slug"] + "|" + selected["job_slug"]
                digest = hashlib.sha256(identity.encode()).hexdigest()[:12]
                name = (f"staged__{pair['gate_target']}__{pair['target']}"
                        f"__s1top{gate['selection_rank']}__s2top{selected['selection_rank']}__{digest}")
                base_job = {"stage": stage, "scope": pair["scope"], "selected": selected,
                            "gate_stage": gate_stage, "gate": gate, "name": name,
                            "negative_label": pair["negative_label"], "mode": "staged"}
                jobs.append(base_job)

                # Keep the benchmark-selected operating point and add a
                # threshold variant targeting 0.80 recall for the endpoint.
                # The CLI selects this threshold from OOF probabilities.
                recall_option = (
                    "--l2-etiology-min-recall"
                    if pair["scope"] == "etiology"
                    else "--l3-cef-min-recall"
                )
                jobs.append({**base_job, "name": f"{name}__recall080",
                             "recall_target": 0.80, "recall_option": recall_option})
    names = [(job["scope"], job["name"]) for job in jobs]
    if len(names) != len(set(names)):
        raise ConfigError("Duplicate benchmark training jobs")
    return jobs


def generate_benchmark(
    a: argparse.Namespace,
    cfg: dict,
    root: Path,
    bind: Path,
    mnt: Path,
) -> dict[str, list[dict]]:
    """Scaffold the exact jobs exported by benchmark step _07.

    All endpoints use full training with fresh benchmark pipelines.
    The original host path is bound as well as /mnt because the exported YAML
    pins absolute source-config and data paths for provenance.
    """
    manifest_path = a.benchmark_runs.resolve()
    manifest = load_mapping(manifest_path)
    if manifest.get("version") != 1 or manifest.get("training_mode") not in {"benchmark_full_refit", "benchmark_modelling"}:
        raise ConfigError(f"Not a benchmark training manifest: {manifest_path}")
    runs = manifest.get("runs")
    if not isinstance(runs, dict):
        raise ConfigError("Benchmark manifest must contain a runs mapping")
    for stage, run in runs.items():
        scope = run.get("scope", BENCHMARK_STAGES.get(stage))
        if scope not in SCOPES:
            raise ConfigError(f"Unknown scope for benchmark stage {stage!r}: {scope!r}")

    training_jobs = benchmark_training_jobs(runs, cfg)

    source_config = Path(manifest["benchmark_config"])
    if not source_config.is_absolute():
        source_config = manifest_path.parent / source_config
    source_config = source_config.resolve()
    checksum = hashlib.sha256(source_config.read_bytes()).hexdigest()
    if checksum != manifest["benchmark_config_sha256"]:
        raise ConfigError("Benchmark YAML changed since _07; regenerate benchmark_model_runs.yml")
    benchmark_cfg = load_mapping(source_config)
    raw_input = Path(benchmark_cfg["data"]["path"])
    input_host = (raw_input if raw_input.is_absolute() else source_config.parent / raw_input).resolve()
    if not input_host.is_file():
        raise ConfigError(f"Benchmark input data not found: {input_host}")
    if a.input_data and a.input_data.resolve() != input_host:
        raise ConfigError("--input-data cannot override the benchmark's pinned data source")
    for source_path in (manifest_path, source_config, input_host):
        mounted(source_path, bind, mnt)

    paths = cfg["paths"]
    defaults = cfg["defaults"]
    scope_config = cfg["scopes"]
    image_host = (bind / paths["singularity_image"]).resolve()
    workdir_mounted = mounted(bind / paths["working_directory"], bind, mnt)
    total = 0
    chosen = SCOPES if a.scope == "all" else (a.scope,)
    jobs_by_scope = {}

    for scope in chosen:
        d = root / scope_config[scope]["directory"]
        jobs = []
        generated = []
        for training_job in training_jobs:
            stage = training_job["stage"]
            if training_job["scope"] != scope:
                continue
            selected = runs[stage]
            if not isinstance(selected, dict) or not selected.get("job_slug"):
                raise ConfigError(f"Invalid benchmark stage {stage!r}")
            name = training_job["name"]
            output = f"01-{name}__training"
            rel = Path("jobs") / f"{name}.sbatch"
            # Same training budget and scheduler resources as custom sepsis runs.
            backend = {"catboost": "catb", "random_forest": "rf", "lightgbm": "lgbm", "xgboost": "xgb"}.get(
                selected["model"].removesuffix("_calibrated").removesuffix("_qcut_only"), defaults["model_type"])
            r = merge(defaults, {"name": name, "study_prefix": name, "model_type": backend})
            storage = f"sqlite:///{mounted(d / 'optuna_studies' / (output + '.db'), bind, mnt)}?timeout=120"
            command_line = command("sepsis", r, mounted(input_host, bind, mnt),
                                   mounted(d / output, bind, mnt), storage)
            command_line += ["--benchmark-runs", str(mounted(manifest_path, bind, mnt)),
                             "--benchmark-stage", stage, "--benchmark-training"]
            if training_job["mode"] == "staged":
                command_line += ["--benchmark-gate-stage", training_job["gate_stage"],
                                 "--benchmark-gate-negative-label", str(training_job["negative_label"]),
                                 "--benchmark-stage2-cohort",
                                 "oof_gate_positive" if scope == "etiology" else "true_gate_positive"]
                if training_job.get("recall_target") is not None:
                    command_line += [training_job["recall_option"],
                                     str(training_job["recall_target"])]
            jobs.append({"name": name, "sbatch": str(rel), "output": output})
            generated.append({
                "name": name,
                "stage": stage,
                "mode": training_job["mode"],
                "gate_stage": training_job.get("gate_stage"),
                "gate_source_job_slug": training_job.get("gate", {}).get("job_slug"),
                "gate_configuration": training_job.get("gate"),
                "endpoint_configuration": selected,
                "cv_splits": r["cv_splits"],
                "source_job_slug": selected["job_slug"],
                "target": selected["target"],
                "model": selected["model"],
                "stage2_recall_target": training_job.get("recall_target"),
                "stage2_recall_option": training_job.get("recall_option"),
                "output_dir": output,
                "sbatch": str(rel),
                "command": command_line,
            })
            if not a.validate_only:
                for folder in (d / "logs", d / "jobs", d / "optuna_studies"):
                    folder.mkdir(parents=True, exist_ok=True)
                job_file = d / rel
                write(
                    job_file,
                    sbatch(scope, r, command_line, bind, mnt, image_host,
                           workdir_mounted, bind_original=True),
                    a.overwrite_generated,
                )
                executable(job_file)

        jobs_by_scope[scope] = jobs
        if a.validate_only:
            print(f"VALID benchmark {scope}: {len(jobs)} run(s)")
        else:
            write(
                d / "benchmark_generated_runs.json",
                json.dumps({
                    "source": "benchmark_modelling",
                    "scope": scope,
                    "benchmark_manifest": str(manifest_path),
                    "benchmark_config_sha256": checksum,
                    "input_data": str(input_host),
                    "runs": generated,
                }, indent=2) + "\n",
                a.overwrite_generated,
            )
            print(f"GENERATED benchmark {scope}: {len(jobs)} run(s) in {d}")
        total += len(jobs)
    print(f"Complete: {total} benchmark training run(s)")
    return jobs_by_scope


def main() -> int:

    a = parse_args()

    cfg = load_mapping(a.config)

    paths = cfg["paths"]
    defaults = cfg["defaults"]
    scopes = cfg["scopes"]

    root = a.workspace_root.resolve()

    if root.name in {
        v["directory"]
        for v in scopes.values()
    }:
        root = root.parent

    bind = Path(
        paths["bind_path"]
    ).resolve()

    mnt = Path(
        paths["mount_path"]
    )

    benchmark_jobs = {}
    if a.source in {"benchmark", "both"}:
        benchmark_jobs = generate_benchmark(a, cfg, root, bind, mnt)
        if a.source == "benchmark":
            if not a.validate_only:
                for scope, jobs in benchmark_jobs.items():
                    path = root / scopes[scope]["directory"] / "_01_run_models.sh"
                    write(path, launcher(jobs), a.overwrite_generated)
                    executable(path)
            return 0

    input_host = (
        a.input_data
        or Path(paths["input_data"])
    ).resolve()

    if not input_host.is_file():
        raise ConfigError(
            f"Input data not found: {input_host}"
        )

    cols = columns(input_host)

    chosen = (
        SCOPES
        if a.scope == "all"
        else (a.scope,)
    )

    total = 0

    for scope in chosen:

        sc = scopes[scope]

        d = root / sc["directory"]

        local_input = (
            d
            / "00-data"
            / input_host.name
        )

        jobs = []
        manifest = []

        seen = set()
        seen_databases = set()
        seen_studies = set()

        for raw in sc["runs"]:

            r = merge(
                defaults,
                raw,
            )

            validate(
                scope,
                r,
            )

            if r["name"] in seen:
                raise ConfigError(
                    f"Duplicate {scope} run: {r['name']}"
                )

            seen.add(
                r["name"]
            )

            if not r.get(
                "enabled",
                True,
            ):
                continue

            missing = sorted(
                required(
                    scope,
                    r,
                )
                - cols
            )

            if missing:
                raise ConfigError(
                    f"{scope}/{r['name']} "
                    f"missing columns: "
                    f"{', '.join(missing)}"
                )

            output = (
                r["name"]
                if r["name"].startswith("01-")
                else f"01-{r['name']}"
            )

            study_template = raw.get(
                "study_prefix",
                sc.get(
                    "study_prefix",
                    "{run}_{model_type}",
                ),
            )

            r["study_prefix"] = (
                per_run_study_prefix(
                    study_template,
                    run=r["name"],
                    output=output,
                    model_type=r["model_type"],
                )
            )

            if r["study_prefix"] in seen_studies:
                raise ConfigError(
                    f"Duplicate {scope} study prefix: "
                    f"{r['study_prefix']}"
                )

            seen_studies.add(
                r["study_prefix"]
            )

            database_template = raw.get(
                "optuna_database",
                sc.get(
                    "optuna_database",
                    "optuna_studies/{output}.db",
                ),
            )

            db_rel = (
                per_run_optuna_database(
                    database_template,
                    run=r["name"],
                    output=output,
                    model_type=r["model_type"],
                )
            )

            if db_rel in seen_databases:
                raise ConfigError(
                    f"Duplicate {scope} Optuna database: "
                    f"{db_rel}"
                )

            seen_databases.add(
                db_rel
            )

            timeout = int(
                r.get(
                    "sqlite_timeout_seconds",
                    120,
                )
            )

            if timeout < 1:
                raise ConfigError(
                    f"{r['name']}: "
                    f"sqlite_timeout_seconds "
                    f"must be >= 1"
                )

            db_host = d / db_rel

            storage = (
                "sqlite:////"
                + str(
                    mounted(
                        db_host,
                        bind,
                        mnt,
                    )
                ).lstrip("/")
                + f"?timeout={timeout}"
            )

            cmd = command(
                scope,
                r,
                mounted(
                    local_input,
                    bind,
                    mnt,
                ),
                mounted(
                    d / output,
                    bind,
                    mnt,
                ),
                storage,
            )

            rel = (
                Path("jobs")
                / f"{r['name']}.sbatch"
            )

            jobs.append(
                {
                    "name": r["name"],
                    "sbatch": str(rel),
                    "output": output,
                }
            )

            manifest.append(
                {
                    "name": r["name"],
                    "output_dir": output,
                    "sbatch": str(rel),
                    "optuna_database": str(db_rel),
                    "optuna_storage": storage,
                    "optuna_study_prefix": r[
                        "study_prefix"
                    ],
                    "command": cmd,
                    "configuration": r,
                }
            )

            if not a.validate_only:

                for x in (
                    d / "logs",
                    d / "00-data",
                    d / "optuna_studies",
                    d / "jobs",
                ):
                    x.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                db_host.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                db_host.touch(
                    exist_ok=True
                )

                # Singularity resolves the image before
                # applying bind mounts, so the .sif must
                # use its host path.
                #
                # Only paths consumed inside the container
                # (such as --pwd and CLI inputs) should be
                # translated to the mounted /mnt path.

                image_host = (
                    bind
                    / paths["singularity_image"]
                ).resolve()

                workdir_mounted = mounted(
                    bind
                    / paths["working_directory"],
                    bind,
                    mnt,
                )

                p = d / rel

                write(
                    p,
                    sbatch(
                        scope,
                        r,
                        cmd,
                        bind,
                        mnt,
                        image_host,
                        workdir_mounted,
                    ),
                    a.overwrite_generated,
                )

                executable(p)

        if not jobs:
            raise ConfigError(
                f"No enabled runs for {scope}"
            )

        combined_jobs = benchmark_jobs.get(scope, []) + jobs
        names = [job["name"] for job in combined_jobs]
        if len(names) != len(set(names)):
            raise ConfigError(f"{scope}: custom and benchmark run names collide")

        if a.validate_only:
            print(
                f"VALID {scope}: "
                f"{len(combined_jobs)} run(s)"
            )

            total += len(combined_jobs)

            continue

        shutil.copy2(
            input_host,
            local_input,
        )

        # ------------------------------------------------------------------
        # Generated helper scripts
        # ------------------------------------------------------------------
        #
        # IMPORTANT:
        #
        # plot_results.py and report_results.py use package-relative imports
        # such as:
        #
        #     from .utils import ...
        #
        # Therefore they MUST be executed as Python modules:
        #
        #     python3 -m mepram.modelling.plot_results
        #
        # rather than:
        #
        #     python3 /path/to/plot_results.py
        #
        # PYTHONPATH points to the directory containing the `mepram` package.
        # ------------------------------------------------------------------

        mepram_pythonpath = bind / "DOC/bd-tools"

        plot_script = textwrap.dedent(
            f"""\
            #!/bin/bash
            set -euo pipefail

            D="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"

            # Make the parent directory of the `mepram` package importable.
            export PYTHONPATH={q(mepram_pythonpath)}:${{PYTHONPATH:-}}

            MEPRAM_PYTHON="${{MEPRAM_PYTHON:-/data/ucct/bi/pipelines/micromamba/envs/mepram-modelling/bin/python}}"
            "$MEPRAM_PYTHON" -m mepram.modelling.plot_results --run-dir "$D"
            """
        )

        report_script = textwrap.dedent(
            f"""\
            #!/bin/bash
            set -euo pipefail

            D="$(cd "$(dirname "${{BASH_SOURCE[0]}}")" && pwd)"

            # Make the parent directory of the `mepram` package importable.
            export PYTHONPATH={q(mepram_pythonpath)}:${{PYTHONPATH:-}}

            MEPRAM_PYTHON="${{MEPRAM_PYTHON:-/data/ucct/bi/pipelines/micromamba/envs/mepram-modelling/bin/python}}"
            "$MEPRAM_PYTHON" -m mepram.modelling.report_results "$D" "$D/README.md"
            """
        )

        files = {
            "_01_run_models.sh": launcher(combined_jobs),
            "_02_plots.sh": plot_script,
            "_03_report.sh": report_script,
        }

        for n, t in files.items():

            p = d / n

            write(
                p,
                t,
                a.overwrite_generated,
            )

            executable(p)

        write(
            d / "generated_runs.json",
            json.dumps(
                {
                    "scope": scope,
                    "input_data": str(input_host),
                    "runs": manifest,
                },
                indent=2,
            )
            + "\n",
            a.overwrite_generated,
        )

        print(
            f"GENERATED {scope}: "
            f"{len(combined_jobs)} run(s) in {d}"
        )

        total += len(combined_jobs)

    print(
        f"Complete: {total} enabled run(s)"
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(
            main()
        )

    except (
        ConfigError,
        KeyError,
        ValueError,
        json.JSONDecodeError,
        yaml.YAMLError,
        OSError,
    ) as e:

        print(
            f"ERROR: {e}",
            file=sys.stderr,
        )

        raise SystemExit(2)
