"""Build benchmark job matrices and render Slurm launch scripts."""
from __future__ import annotations

from pathlib import Path
from textwrap import dedent
from typing import Iterable, List
from dataclasses import replace

from .types import BenchmarkConfig, BenchmarkJob


def build_job_matrix(config: BenchmarkConfig) -> List[BenchmarkJob]:
    jobs: List[BenchmarkJob] = []
    sampling_config = config.raw.get("oversampling", {})
    oversampling = sampling_config.get("methods", ["none", "smotenc"])
    if not oversampling or any(method not in {"none", "smotenc"} for method in oversampling):
        raise ValueError("oversampling.methods must contain 'none' and/or 'smotenc'")
    algorithm_configs = {
        item["name"]: item
        for item in config.raw.get("models", [])
        if isinstance(item, dict) and "name" in item
    }
    missing_variants = _missing_data_variants(config.raw)
    encoder_variants = _encoder_variants(config.raw.get("autoencoder", {}))
    for target in config.targets:
        methods = oversampling if target.task_type in {"binary", "multiclass", "conditional_binary"} else ["none"]
        for model_name in config.models:
            allowed_target_types = algorithm_configs.get(model_name, {}).get("target_types")
            if allowed_target_types and target.task_type not in allowed_target_types:
                continue
            base_feature_policy = config.feature_policies[
                config.model_feature_policies.get(model_name, "default")
            ]
            for feature_view in config.feature_views:
                feature_policy = base_feature_policy
                if feature_view.qcut_numeric is not None:
                    if feature_view.qcut_numeric not in {"append", "replace"}:
                        raise ValueError(
                            f"Feature view '{feature_view.name}' has unsupported "
                            f"qcut_numeric='{feature_view.qcut_numeric}'."
                        )
                    feature_policy = replace(
                        feature_policy,
                        name=f"{feature_policy.name}__{feature_view.name}",
                        qcut_numeric=feature_view.qcut_numeric,
                        qcut_bins=feature_view.qcut_bins or feature_policy.qcut_bins,
                    )
                for feature_set in config.feature_sets:
                    for method in methods:
                        if method == "smotenc" and model_name.startswith("dummy"):
                            continue
                        for missing_variant in missing_variants:
                            strategy = missing_variant["missing_data_strategy"]
                            # Native NaNs are supported by the tree libraries;
                            # sklearn linear/NN/SVM models still require imputation.
                            if strategy == "native_nan" and not model_name.startswith(("catboost", "xgboost", "lightgbm")):
                                continue
                            if strategy == "native_nan" and method == "smotenc":
                                continue
                            if strategy in {"masked_dae", "mixed_dae", "miwae"} and not missing_variant["missingness_indicators"]:
                                continue
                            strategy_policy = replace(
                                feature_policy,
                                impute_numeric=missing_variant["numeric_imputation"],
                                max_feature_missing_fraction=missing_variant["missingness_threshold"],
                            )
                            strategy_encoders = missing_variant.get("encoder_variants", encoder_variants)
                            for encoder_variant in strategy_encoders:
                                if method == "smotenc" and encoder_variant["encoder_architecture"] != "none":
                                    continue
                                jobs.append(BenchmarkJob(
                                    index=len(jobs), target=target, model_name=model_name,
                                    feature_policy=strategy_policy, feature_view=feature_view,
                                    feature_set=feature_set, oversampling=method,
                                    missing_data_strategy=strategy,
                                    missingness_threshold=missing_variant["missingness_threshold"],
                                    missingness_indicators=missing_variant["missingness_indicators"],
                                    oversampling_strategy=sampling_config.get("sampling_strategy", "auto"),
                                    smotenc_k_neighbors=int(sampling_config.get("k_neighbors", 5)),
                                    **encoder_variant,
                                ))
    return jobs


def _missing_data_variants(raw: dict) -> list[dict]:
    """Expand missing-data strategies while preserving legacy configs."""
    matrix = raw.get("matrix", {}) or {}
    configured = matrix.get("missing_data_strategies")
    new_axis = configured is not None
    if configured is None:
        configured = matrix.get("imputation_methods", ["median"])
    thresholds = matrix.get("missingness_thresholds")
    if thresholds is None:
        scenarios = matrix.get("missingness_scenarios", [{"max_feature_missing_fraction": None}])
        thresholds = [scenario.get("max_feature_missing_fraction") for scenario in scenarios]
    indicators = matrix.get("missingness_indicators", [False])
    autoencoder = raw.get("autoencoder", {}) or {}
    variants = []
    for strategy in configured:
        strategy = str(strategy).lower()
        if strategy not in {"mean", "median", "knn", "mice", "missforest", "native_nan", "masked_dae", "mixed_dae", "miwae"}:
            raise ValueError(f"Unsupported missing_data_strategy: {strategy}")
        if strategy == "native_nan":
            numeric_imputation = "native_nan"
        elif strategy in {"masked_dae", "mixed_dae", "miwae"}:
            numeric_imputation = str(autoencoder.get("initial_imputation", "median"))
        else:
            numeric_imputation = strategy
        encoder_variants = None
        if strategy in {"masked_dae", "mixed_dae", "miwae"}:
            architecture = {"masked_dae": "masked", "mixed_dae": "denoising", "miwae": "miwae"}[strategy]
            encoder_variants = []
            dimensions = autoencoder.get("latent_dimensions", [16, 32])
            masks = autoencoder.get("corruption_rates", [0.15, 0.30])
            for dimension in dimensions:
                rates = masks if strategy != "miwae" else [0.0]
                for rate in rates:
                    encoder_variants.append(_normalise_encoder_variant({
                        "architecture": architecture,
                        "strategy": "imputation",
                        "latent_dimension": dimension,
                        "corruption_rate": rate,
                        "missingness_mask": True,
                    }))
        elif new_axis:
            encoder_variants = [_normalise_encoder_variant({"architecture": "none"})]
        for threshold in thresholds:
            if threshold is not None and not 0 <= float(threshold) <= 1:
                raise ValueError("missingness_thresholds must be between 0 and 1 or null")
            for indicator in indicators:
                variants.append({
                    "missing_data_strategy": strategy,
                    "numeric_imputation": numeric_imputation,
                    "missingness_threshold": None if threshold is None else float(threshold),
                    "missingness_indicators": bool(indicator),
                    **({"encoder_variants": encoder_variants} if encoder_variants is not None else {}),
                })
    return variants


def _encoder_variants(config: dict | None) -> list[dict]:
    """Expand the optional encoder search space without affecting old configs."""
    config = config or {}
    if not config.get("enabled", False):
        return [{"encoder_architecture": "none", "representation_strategy": "imputation",
                 "latent_dimension": None, "corruption_rate": 0.0,
                 "mortality_loss_weight": 0.0, "missingness_mask": True}]

    explicit = config.get("variants")
    if explicit:
        variants = []
        for item in explicit:
            item = dict(item)
            item.setdefault("missingness_mask", config.get("missingness_mask", True))
            variants.append(_normalise_encoder_variant(item))
        return variants

    architectures = list(config.get("architectures", ["none"]))
    strategies = list(config.get("strategies", ["imputation"]))
    latent_dimensions = [int(value) for value in config.get("latent_dimensions", [16])]
    corruption_rates = [float(value) for value in config.get("corruption_rates", [0.1])]
    mortality_weights = [float(value) for value in config.get("mortality_loss_weight", [0.1])]
    variants = []
    for architecture in architectures:
        architecture = str(architecture).lower()
        if architecture == "none":
            variants.append(_normalise_encoder_variant({"architecture": "none"}))
            continue
        if architecture not in {"standard", "denoising", "masked", "supervised", "miwae"}:
            raise ValueError(f"Unsupported autoencoder architecture: {architecture}")
        for strategy in strategies:
            if strategy not in {"imputation", "latent", "hybrid"}:
                raise ValueError(f"Unsupported autoencoder strategy: {strategy}")
            rates = corruption_rates if architecture in {"denoising", "masked"} else [0.0]
            weights = mortality_weights if architecture == "supervised" else [0.0]
            for latent_dimension in latent_dimensions:
                for corruption_rate in rates:
                    for mortality_loss_weight in weights:
                        variants.append(_normalise_encoder_variant({
                            "architecture": architecture,
                            "strategy": strategy,
                            "latent_dimension": latent_dimension,
                            "corruption_rate": corruption_rate,
                            "mortality_loss_weight": mortality_loss_weight,
                            "missingness_mask": config.get("missingness_mask", True),
                        }))
    return variants


def _normalise_encoder_variant(item: dict) -> dict:
    architecture = str(item.get("architecture", item.get("encoder_architecture", "none"))).lower()
    strategy = str(item.get("strategy", item.get("representation_strategy", "imputation"))).lower()
    if architecture == "none":
        return {
            "encoder_architecture": "none",
            "representation_strategy": "imputation",
            "latent_dimension": None,
            "corruption_rate": 0.0,
            "mortality_loss_weight": 0.0,
            "missingness_mask": bool(item.get("missingness_mask", True)),
        }
    if architecture not in {"standard", "denoising", "masked", "supervised", "miwae"}:
        raise ValueError(f"Unsupported autoencoder architecture: {architecture}")
    if strategy not in {"imputation", "latent", "hybrid"}:
        raise ValueError(f"Unsupported autoencoder strategy: {strategy}")
    if architecture not in {"denoising", "masked"} and float(item.get("corruption_rate", 0.0)) != 0:
        raise ValueError(f"corruption_rate is only valid for denoising/masked encoders: {architecture}")
    if architecture != "supervised" and float(item.get("mortality_loss_weight", 0.0)) != 0:
        raise ValueError(f"mortality_loss_weight is only valid for supervised encoders: {architecture}")
    latent = item.get("latent_dimension")
    if latent is None or int(latent) < 1:
        raise ValueError("Autoencoder latent_dimension must be positive for enabled encoders")
    corruption = float(item.get("corruption_rate", 0.0))
    if not 0 <= corruption < 1:
        raise ValueError("Autoencoder corruption_rate must be in [0, 1)")
    return {
        "encoder_architecture": architecture,
        "representation_strategy": strategy,
        "latent_dimension": int(latent),
        "corruption_rate": corruption,
        "mortality_loss_weight": float(item.get("mortality_loss_weight", 0.0)),
        "missingness_mask": bool(item.get("missingness_mask", True)),
    }


def get_job_by_index(jobs: List[BenchmarkJob], index: int) -> BenchmarkJob:
    if index < 0 or index >= len(jobs):
        raise IndexError(f"Array index {index} is outside the benchmark matrix 0-{len(jobs) - 1}.")
    return jobs[index]


def format_job_matrix(jobs: Iterable[BenchmarkJob]) -> str:
    rows = ["index\ttarget\ttask_type\tmodel\tfeature_policy\tfeature_view\tfeature_set\toversampling\tmissing_data_strategy\tmissingness_threshold\tmissingness_indicators\tencoder_architecture\trepresentation_strategy\tlatent_dimension\tcorruption_rate\tmortality_loss_weight\tmissingness_mask"]
    rows.extend("\t".join([
        str(job.index), job.target.name, job.target.task_type, job.model_name,
        job.feature_policy.name, job.feature_view.name, job.feature_set.name,
        job.oversampling,
        job.missing_data_strategy, str(job.missingness_threshold), str(job.missingness_indicators),
        job.encoder_architecture, job.representation_strategy,
        str(job.latent_dimension or ""), str(job.corruption_rate),
        str(job.mortality_loss_weight),
        str(job.missingness_mask),
    ]) for job in jobs)
    return "\n".join(rows)


def format_slurm_array(jobs: List[BenchmarkJob]) -> str:
    if not jobs:
        raise ValueError("Cannot build a Slurm array for an empty job matrix.")
    indices = sorted(job.index for job in jobs)
    ranges = []
    start = previous = indices[0]
    for index in indices[1:]:
        if index == previous + 1:
            previous = index
            continue
        ranges.append(f"{start}-{previous}" if start != previous else str(start))
        start = previous = index
    ranges.append(f"{start}-{previous}" if start != previous else str(start))
    return f"#SBATCH --array={','.join(ranges)}"


def render_slurm_script(
    config: BenchmarkConfig,
    jobs: list[BenchmarkJob],
    *,
    invoked_script_path: Path | str | None = None,
) -> str:
    slurm = config.raw.get("slurm", {})
    script_path = _resolve_script_path(
        slurm.get("script_path", "ml_benchmark/run_benchmark.py"),
        invoked_script_path=invoked_script_path,
    )
    array_line = format_slurm_array(jobs)
    if slurm.get("max_parallel_tasks"):
        array_line += f"%{int(slurm['max_parallel_tasks'])}"
    cpus = int(slurm.get("cpus_per_task", 1))
    directives = [
        "#!/bin/bash", f"#SBATCH --job-name={slurm.get('job_name', 'ml_benchmark')}",
        array_line, "#SBATCH --ntasks=1", f"#SBATCH --cpus-per-task={cpus}",
    ]
    for key in ("partition", "nodelist"):
        if slurm.get(key):
            directives.append(f"#SBATCH --{key}={slurm[key]}")
    directives.extend([
        f"#SBATCH --mem={slurm.get('mem', '8G')}",
        f"#SBATCH --time={slurm.get('time', '02:00:00')}",
        f"#SBATCH --output={slurm.get('output', 'logs/benchmark_%A_%a.out')}",
        f"#SBATCH --error={slurm.get('error', 'logs/benchmark_%A_%a.err')}",
    ])
    body = dedent(f"""\
        set -euo pipefail
        export OMP_NUM_THREADS="${{SLURM_CPUS_PER_TASK:-{cpus}}}"
        export OPENBLAS_NUM_THREADS="${{SLURM_CPUS_PER_TASK:-{cpus}}}"
        export MKL_NUM_THREADS="${{SLURM_CPUS_PER_TASK:-{cpus}}}"
        export NUMEXPR_NUM_THREADS="${{SLURM_CPUS_PER_TASK:-{cpus}}}"
        export OMP_DYNAMIC=FALSE
        export MKL_DYNAMIC=FALSE
        "${{PYTHON_BIN:-python3}}" {script_path} \\
          --config {config.path} \\
          --array-index "$SLURM_ARRAY_TASK_ID"
        """)
    return "\n".join(directives) + "\n" + body


def _resolve_script_path(script_path: str, *, invoked_script_path=None) -> str:
    path = Path(script_path)
    if path.is_absolute():
        return str(path)
    if invoked_script_path is not None:
        invoked = Path(invoked_script_path)
        if invoked.name == path.name:
            return str(invoked.resolve())
    package_path = Path(__file__).resolve().parents[1] / path
    return str(package_path) if package_path.exists() else str(path.resolve())


def write_slurm_script(config, jobs, output_path, *, invoked_script_path=None) -> Path:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        render_slurm_script(config, jobs, invoked_script_path=invoked_script_path),
        encoding="utf-8",
    )
    return output_path
