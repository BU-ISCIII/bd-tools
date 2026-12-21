"""Small, optional MLflow adapter for benchmark and modelling runs.

The modelling code remains responsible for producing the existing filesystem
artifacts. This adapter mirrors parameters, metrics, status and artifacts into
MLflow when enabled, without importing MLflow when tracking is disabled.
"""

from __future__ import annotations

import math
import os
import re
import hashlib
import json
import platform
import subprocess
import sys
import tempfile
import time
import warnings
from contextlib import contextmanager
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

try:
    import resource
except ImportError:  # pragma: no cover - Windows
    resource = None


def _sqlite_database_path(uri: str) -> Path | None:
    """Return the local SQLite path for a SQLAlchemy SQLite URI."""
    if not uri.startswith("sqlite:///"):
        return None
    value = uri[len("sqlite:///") :].split("?", 1)[0]
    path = Path(value)
    return path if path.is_absolute() else Path.cwd() / path


@contextmanager
def _tracking_initialization_lock(uri: str):
    """Serialize MLflow/Alembic initialization for concurrent array workers."""
    database = _sqlite_database_path(uri)
    if database is None:
        yield
        return

    # MLflow initializes/upgrades the database inside set_experiment(). A
    # Slurm array can enter that code concurrently, causing Alembic's
    # temporary migration table to collide. The lock is only held during
    # initialization; normal run/metric writes remain concurrent.
    import fcntl

    database.parent.mkdir(parents=True, exist_ok=True)
    lock_path = database.with_name(f"{database.name}.init.lock")
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _raw_config(config: Any) -> dict[str, Any]:
    raw = getattr(config, "raw", config)
    return raw if isinstance(raw, Mapping) else {}


def _settings(config: Any) -> dict[str, Any]:
    value = _raw_config(config).get("tracking", {})
    return dict(value) if isinstance(value, Mapping) else {}


def tracking_enabled(config: Any) -> bool:
    return bool(_settings(config).get("enabled", False))


def _validate_tracking_uri(uri: str | None) -> str | None:
    """Allow only explicit remote/SQLite tracking backends.

    MLflow otherwise falls back to its local file store (normally ``./mlruns``)
    when no URI is configured.  That fallback is accidental and undesirable
    for the benchmark, whose canonical backend is the shared SQLite database.
    """
    value = str(uri or "").strip()
    if not value:
        return "no tracking URI is configured"
    if value.startswith("file:") or "://" not in value:
        return f"unsupported file/local tracking URI: {value}"
    return None


def _experiment_name(config: Any) -> str:
    """Resolve an explicit or output-directory-derived MLflow experiment."""
    configured = _settings(config).get("experiment")
    if configured and str(configured).strip().lower() not in {"auto", "output_dir"}:
        return str(configured).strip()

    output_dir = _raw_config(config).get("output_dir")
    if output_dir:
        path = Path(str(output_dir)).expanduser()
        # Prepared benchmark configs point to <benchmark-run>/results. Use the
        # benchmark-run directory as the experiment name, not "results".
        name = path.parent.name if path.name == "results" else path.name
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._-")
        if name:
            return name
    return "bacthecom"


def _artifact_location(config: Any, experiment: str) -> str | None:
    configured = _settings(config).get("artifact_location")
    if configured:
        return str(Path(str(configured)).expanduser().resolve())
    return None


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    flattened: dict[str, Any] = {}
    if isinstance(value, Mapping):
        for key, child in value.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(_flatten(child, name))
    elif isinstance(value, (list, tuple)):
        if all(not isinstance(item, (Mapping, list, tuple)) for item in value):
            flattened[prefix] = ",".join(str(item) for item in value)
    elif prefix:
        flattened[prefix] = value
    return flattened


def _safe_metric(value: Any) -> float | None:
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        number = float(value)
        return number if math.isfinite(number) else None
    return None


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(child) for key, child in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(child) for child in value]
    if hasattr(value, "item"):
        try:
            return value.item()
        except Exception:
            pass
    if isinstance(value, Path):
        return str(value)
    try:
        json.dumps(value)
        return value
    except (TypeError, ValueError):
        return str(value)


def _repository_root(path: Path) -> Path | None:
    current = path.resolve() if path.exists() else path.absolute()
    for candidate in (current, *current.parents):
        if (candidate / ".git").exists():
            return candidate
    return None


def _git_metadata(path: Path) -> dict[str, Any]:
    root = _repository_root(path)
    if root is None:
        return {"repository": None, "commit": None, "working_tree_status": None}

    def run(*args: str) -> str | None:
        try:
            result = subprocess.run(
                ["git", "-C", str(root), *args],
                check=True,
                capture_output=True,
                text=True,
            )
            return result.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None

    status = run("status", "--porcelain")
    return {
        "repository": str(root),
        "commit": run("rev-parse", "HEAD"),
        "branch": run("branch", "--show-current"),
        "working_tree_status": "clean" if status == "" else status,
    }


def _software_versions() -> dict[str, str]:
    import importlib.metadata

    packages = [
        "mlflow", "numpy", "pandas", "scikit-learn", "scipy", "joblib",
        "xgboost", "lightgbm", "catboost", "imbalanced-learn", "optuna",
    ]
    versions = {"python": platform.python_version(), "platform": platform.platform()}
    for package in packages:
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def _sha256(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _dataset_metadata(path: Path, cache_root: Path | None = None) -> dict[str, Any]:
    metadata: dict[str, Any] = {
        "path": str(path),
        "exists": path.is_file(),
    }
    if not path.is_file():
        return metadata

    stat = path.stat()
    metadata.update({"bytes": stat.st_size, "modified_ns": stat.st_mtime_ns})
    cache_path = (cache_root or path.parent) / ".bacthecom_dataset_fingerprints.json"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    key = str(path.resolve())
    cache: dict[str, Any] = {}
    try:
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        pass
    cached = cache.get(key, {})
    if cached.get("bytes") == stat.st_size and cached.get("modified_ns") == stat.st_mtime_ns:
        metadata["sha256"] = cached.get("sha256")
        if cached.get("rows") is not None:
            metadata.update({"rows": int(cached["rows"]), "columns": int(cached["columns"])})
    else:
        metadata["sha256"] = _sha256(path)
        cache[key] = {
            "bytes": stat.st_size,
            "modified_ns": stat.st_mtime_ns,
            "sha256": metadata["sha256"],
        }
        try:
            cache_path.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
        except OSError:
            pass
    if "rows" not in metadata:
        try:
            frame = pd.read_csv(path)
            metadata.update({"rows": int(len(frame)), "columns": int(len(frame.columns))})
            cache[key].update({"rows": metadata["rows"], "columns": metadata["columns"]})
            try:
                cache_path.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")
            except OSError:
                pass
        except Exception as error:
            metadata["read_error"] = repr(error)
    return metadata


class TrackingSession:
    """Context manager that mirrors one workflow run to MLflow when enabled."""

    def __init__(
        self,
        config: Any,
        run_name: str,
        *,
        params: Mapping[str, Any] | None = None,
        tags: Mapping[str, Any] | None = None,
        nested: bool = False,
    ) -> None:
        self.config = config
        self.settings = _settings(config)
        self.run_name = str(run_name)
        self.params = dict(params or {})
        self.tags = {str(key): str(value) for key, value in (tags or {}).items()}
        self.nested = nested
        self.mlflow = None
        self.run = None
        self.started_at = time.monotonic()
        self._status_override: str | None = None

    def __enter__(self) -> "TrackingSession":
        if not self.settings.get("enabled", False):
            return self
        try:
            import mlflow
        except ImportError as error:  # pragma: no cover - depends on environment
            if self.settings.get("strict", False):
                raise RuntimeError(
                    "MLflow tracking is enabled but the 'mlflow' package is not installed."
                ) from error
            warnings.warn(
                "MLflow tracking is enabled but unavailable; continuing without tracking.",
                RuntimeWarning,
                stacklevel=2,
            )
            return self

        self.mlflow = mlflow
        uri = os.environ.get("MLFLOW_TRACKING_URI", self.settings.get("tracking_uri"))
        uri_error = _validate_tracking_uri(uri)
        if uri_error:
            message = (
                f"MLflow tracking disabled: {uri_error}. "
                "An explicit SQLite or MLflow server URI is required; "
                "the local ./mlruns file store will not be created."
            )
            if self.settings.get("strict", False):
                raise RuntimeError(message)
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            self.mlflow = None
            return self
        mlflow.set_tracking_uri(str(uri))
        experiment = _experiment_name(self.config)
        parent_run_id = os.environ.get("MLFLOW_PARENT_RUN_ID") or self.settings.get("parent_run_id")
        if parent_run_id:
            self.tags.setdefault("mlflow.parentRunId", str(parent_run_id))
            self.nested = True
        try:
            with _tracking_initialization_lock(str(uri or "")):
                existing = mlflow.get_experiment_by_name(experiment)
                if existing is None:
                    artifact_location = _artifact_location(self.config, experiment)
                    mlflow.create_experiment(
                        experiment,
                        artifact_location=artifact_location,
                    )
                mlflow.set_experiment(experiment)
            self.run = mlflow.start_run(
                run_name=self.run_name,
                nested=self.nested,
                tags=self.tags,
            )
            if self.params:
                self.log_params(self.params)
            self.log_params({
                "tracking.experiment": experiment,
                "runtime.slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "runtime.slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
                "runtime.slurm_cpus_per_task": os.environ.get("SLURM_CPUS_PER_TASK"),
                "runtime.slurm_mem_per_node": os.environ.get("SLURM_MEM_PER_NODE"),
                "runtime.slurm_partition": os.environ.get("SLURM_JOB_PARTITION"),
                "runtime.slurm_nodelist": os.environ.get("SLURM_JOB_NODELIST"),
                "runtime.slurm_time_limit": os.environ.get("SLURM_TIMELIMIT"),
            })
        except Exception as error:
            if self.settings.get("strict", False):
                raise
            warnings.warn(
                f"MLflow initialization failed; continuing without tracking: {error}",
                RuntimeWarning,
                stacklevel=2,
            )
            self.mlflow = None
            self.run = None
        return self

    @property
    def run_id(self) -> str | None:
        return self.run.info.run_id if self.run is not None else None

    def log_params(self, values: Mapping[str, Any]) -> None:
        if self.mlflow is None or self.run is None:
            return
        params = {}
        for key, value in _flatten(values).items():
            if value is None:
                continue
            params[key[:250]] = str(value)[:500]
        if params:
            try:
                self.mlflow.log_params(params)
            except Exception as error:
                self._tracking_warning("parameter logging", error)

    def log_metrics(self, values: Mapping[str, Any], prefix: str = "") -> None:
        if self.mlflow is None or self.run is None:
            return
        metrics = {}
        for key, value in _flatten(values, prefix).items():
            number = _safe_metric(value)
            if number is not None:
                metrics[key.replace(".", "/")[:250]] = number
        if metrics:
            try:
                self.mlflow.log_metrics(metrics)
            except Exception as error:
                self._tracking_warning("metric logging", error)

    def set_tag(self, key: str, value: Any) -> None:
        if self.mlflow is not None and self.run is not None:
            if str(key) == "status":
                self._status_override = str(value)
            try:
                self.mlflow.set_tag(str(key), str(value))
            except Exception as error:
                self._tracking_warning("tag logging", error)

    def log_artifacts(self, directory: Path, artifact_path: str | None = None) -> None:
        if self.mlflow is None or self.run is None:
            return
        directory = Path(directory)
        if directory.is_dir() and self.settings.get("log_artifacts", True):
            try:
                self.mlflow.log_artifacts(str(directory), artifact_path=artifact_path)
            except Exception as error:
                self._tracking_warning("artifact logging", error)

    def log_artifact(self, path: Path, artifact_path: str | None = None) -> None:
        if (
            self.mlflow is None
            or self.run is None
            or not self.settings.get("log_artifacts", True)
        ):
            return
        path = Path(path)
        if path.is_file():
            try:
                self.mlflow.log_artifact(str(path), artifact_path=artifact_path)
            except Exception as error:
                self._tracking_warning("artifact logging", error)

    def _tracking_warning(self, operation: str, error: Exception) -> None:
        if self.settings.get("strict", False):
            raise error
        warnings.warn(
            f"MLflow {operation} failed; continuing benchmark: {error}",
            RuntimeWarning,
            stacklevel=2,
        )

    def log_json_artifact(self, payload: Any, filename: str, artifact_path: str) -> None:
        if self.mlflow is None or self.run is None:
            return
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / filename
            path.write_text(json.dumps(_jsonable(payload), indent=2, default=str) + "\n", encoding="utf-8")
            self.log_artifact(path, artifact_path=artifact_path)

    def log_benchmark_context(
        self,
        config: Any,
        *,
        job: Mapping[str, Any] | None = None,
        output_dir: Path | None = None,
        data_path: Path | None = None,
        dataset_summary: Mapping[str, Any] | None = None,
    ) -> None:
        """Log reproducibility metadata without logging source/patient data."""
        if self.mlflow is None or self.run is None:
            return
        raw = _raw_config(config)
        config_path = Path(getattr(config, "path", "")) if getattr(config, "path", None) else None
        source_value = _settings(config).get("source_config")
        source_path = Path(str(source_value)) if source_value else config_path
        if source_path and not source_path.is_file() and config_path and config_path.is_file():
            source_path = config_path
        root = _repository_root(config_path or Path.cwd())
        tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", self.settings.get("tracking_uri", ""))
        database_path = _sqlite_database_path(str(tracking_uri))
        if data_path:
            with _tracking_initialization_lock(str(tracking_uri)):
                dataset = _dataset_metadata(data_path, database_path.parent if database_path else None)
        else:
            dataset = {}
        git = _git_metadata(config_path or Path.cwd())
        versions = _software_versions()
        metadata = {
            "dataset": {**dataset, **(_jsonable(dataset_summary or {}))},
            "git": git,
            "software": versions,
            "config_path": str(config_path) if config_path else None,
            "source_config_path": str(source_path) if source_path else None,
            "output_dir": str(output_dir) if output_dir else None,
        }
        self.log_json_artifact(metadata, "reproducibility.json", "config")
        self.log_json_artifact(versions, "software_versions.json", "config")
        requirements = "\n".join(
            f"{name}=={version}"
            for name, version in sorted(versions.items())
            if name not in {"python", "platform"}
        ) + "\n"
        with tempfile.TemporaryDirectory() as directory:
            requirements_path = Path(directory) / "requirements.txt"
            requirements_path.write_text(requirements, encoding="utf-8")
            self.log_artifact(requirements_path, artifact_path="config")
        self.log_json_artifact(git, "git_metadata.json", "config")
        self.log_json_artifact(dataset, "dataset_metadata.json", "config")
        if config_path and config_path.is_file():
            self.log_artifact(config_path, artifact_path="config/resolved")
            try:
                self.log_json_artifact(raw, "resolved_config.json", "config/resolved")
            except Exception as error:
                self._tracking_warning("configuration serialization", error)
        if source_path and source_path.is_file():
            if source_path.resolve() != (config_path.resolve() if config_path and config_path.is_file() else None):
                self.log_artifact(source_path, artifact_path="config/original")
            try:
                source_payload = (
                    json.loads(source_path.read_text(encoding="utf-8"))
                    if source_path.suffix.lower() == ".json"
                    else yaml.safe_load(source_path.read_text(encoding="utf-8"))
                )
                self.log_json_artifact(source_payload or {}, "original_config.json", "config/original")
            except Exception as error:
                self._tracking_warning("source configuration serialization", error)

        reference_candidates = []
        configured_reference = raw.get("reference_ranges_path")
        if configured_reference:
            reference_candidates.append(Path(str(configured_reference)))
        if root:
            reference_candidates.append(root / "RAW/rangos_bioquímicos/biochemical_reference_intervals.yml")
        for reference in reference_candidates:
            if reference.is_file():
                self.log_artifact(reference, artifact_path="config/clinical_reference_ranges")
                break

        self.log_params({
            "reproducibility.dataset_sha256": dataset.get("sha256"),
            "reproducibility.dataset_rows": dataset.get("rows"),
            "reproducibility.dataset_columns": dataset.get("columns"),
            "reproducibility.git_commit": git.get("commit"),
            "reproducibility.git_worktree": git.get("working_tree_status"),
            "reproducibility.python": versions.get("python"),
            "reproducibility.mlflow": versions.get("mlflow"),
        })

    def log_benchmark_artifacts(self, output_dir: Path) -> None:
        """Log safe, non-patient-level benchmark artifacts by category."""
        if self.mlflow is None or self.run is None or not self.settings.get("log_artifacts", True):
            return
        output_dir = Path(output_dir)
        categories = {
            "evaluation": {
                "summary.json", "diagnostics_manifest.json", "cv_results.csv",
                "hospital_split_balance.csv", "thresholds.json",
            },
            "feature_selection": {
                "final_features.csv", "feature_filtering_audit.csv",
                "shap_rfecv_history.csv", "shap_rfecv_selected_features.csv",
            },
            "optimization": {
                "best_params.json", "tuning_trials.csv", "optuna_study.db",
            },
            "preprocessing": {
                "imputation_report.csv", "correlation_matrix.csv",
                "correlation_pairs.csv", "preprocessing_audit/audit.json",
                "preprocessing_audit/missingness_by_feature.csv",
                "preprocessing_audit/missingness_by_partition.csv",
                "preprocessing_audit/constant_features.csv",
                "preprocessing_audit/correlation_matrix.csv",
                "preprocessing_audit/correlation_pairs.csv",
                "preprocessing_audit/correlated_features_dropped.csv",
                "preprocessing_audit/iqr_outlier_summary.csv",
                "preprocessing_audit/imputation_values.csv",
            },
            "models": {"fitted_pipeline.joblib"},
        }
        for category, relative_paths in categories.items():
            for relative in sorted(relative_paths):
                path = output_dir / relative
                if path.is_file():
                    self.log_artifact(path, artifact_path=category)
        reports = output_dir / "reports"
        if reports.is_dir():
            self.log_artifacts(reports, artifact_path="reports")
        optuna_reports = output_dir / "optuna_reports"
        if optuna_reports.is_dir():
            self.log_artifacts(optuna_reports, artifact_path="optimization/optuna_reports")

    def log_benchmark_fold_metrics(self, output_dir: Path) -> None:
        """Log fold-level metrics from the existing privacy-safe CSV output."""
        if self.mlflow is None or self.run is None:
            return
        path = Path(output_dir) / "cv_results.csv"
        if not path.is_file():
            return
        try:
            frame = pd.read_csv(path)
            metric_columns = [
                column for column in frame.select_dtypes(include="number").columns
                if column not in {"fold", "train_rows", "validation_rows"}
            ]
            values: dict[str, float] = {}
            for row_number, row in frame.iterrows():
                evaluation = str(row.get("evaluation", "stratified_pooled"))
                fold = row.get("fold", row_number)
                prefix = f"validation/{evaluation}/fold_{fold}"
                for column in metric_columns:
                    value = _safe_metric(row.get(column))
                    if value is not None:
                        values[f"{prefix}/{column}"] = value
            self.log_metrics(values)
        except Exception as error:
            self._tracking_warning("fold metric logging", error)

    def log_model(self, model: Any, *, input_columns: list[str] | None = None, input_dtypes: Mapping[str, str] | None = None) -> None:
        """Optionally log the complete fitted sklearn pipeline as an MLflow model."""
        if self.mlflow is None or self.run is None or not self.settings.get("log_model", False):
            return
        try:
            import mlflow.sklearn
            from mlflow.models import ModelSignature
            from mlflow.types import ColSpec, Schema

            columns = input_columns or []
            dtypes = input_dtypes or {}
            inputs = []
            for column in columns:
                dtype = str(dtypes.get(column, "float64"))
                mlflow_type = "double" if any(token in dtype for token in ("float", "double")) else "long" if "int" in dtype else "string"
                inputs.append(ColSpec(mlflow_type, name=column))
            signature = ModelSignature(inputs=Schema(inputs)) if inputs else None
            requirements = [
                f"{name}=={version}"
                for name, version in _software_versions().items()
                if name not in {"python", "platform", "mlflow"}
            ]
            kwargs = {"signature": signature, "pip_requirements": requirements} if signature else {"pip_requirements": requirements}
            try:
                mlflow.sklearn.log_model(model, name="fitted_pipeline", **kwargs)
            except TypeError:
                mlflow.sklearn.log_model(model, artifact_path="fitted_pipeline", **kwargs)
        except Exception as error:
            self._tracking_warning("sklearn model logging", error)

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        if self.mlflow is None or self.run is None:
            return False
        elapsed = time.monotonic() - self.started_at
        try:
            self.mlflow.log_metric("runtime/execution_time_seconds", float(elapsed))
            if resource is not None:
                usage = resource.getrusage(resource.RUSAGE_SELF)
                max_rss = float(usage.ru_maxrss) / (1024.0 if sys.platform != "darwin" else (1024.0 * 1024.0))
                self.mlflow.log_metric("runtime/max_rss_mb", max_rss)
                self.mlflow.log_metric("runtime/cpu_time_seconds", float(usage.ru_utime + usage.ru_stime))
            self.mlflow.set_tag("status", self._status_override or ("failed" if exc_type else "completed"))
            self.mlflow.set_tag("runtime/host", platform.node())
        except Exception as error:
            self._tracking_warning("runtime/status logging", error)
        if exc_value is not None:
            self.set_tag("exception", repr(exc_value)[:500])
        status = self._status_override or ("failed" if exc_type else "completed")
        self.mlflow.end_run(status="FAILED" if status == "failed" else "FINISHED")
        return False
