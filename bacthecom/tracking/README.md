# BactHeCom experiment tracking

`TrackingSession` is an optional MLflow adapter shared by the benchmark and
full-data modelling workflows. Existing run folders remain the source of the
reproducible CSV, JSON, prediction, SHAP and model artifacts; when enabled,
the same run metadata and artifacts are mirrored to MLflow.

Set `tracking.enabled: true` in the relevant configuration and provide an
explicit SQLite or MLflow server URI, or set `MLFLOW_TRACKING_URI` in the
environment. The adapter rejects missing, local-file, and `./mlruns` URIs;
it never falls back to creating an `mlruns` directory.

The adapter provides:

- one independently searchable run per benchmark combination, with optional
  `MLFLOW_PARENT_RUN_ID` parent tags;
- flattened job/config/model parameters and explicit target, hospital,
  preprocessing, balancing, threshold and split tags;
- configuration, Git, dataset fingerprint/dimensions/prevalence, clinical
  reference-range and software-version artifacts;
- runtime, peak-memory, Slurm, aggregate, fold and hospital-scoped metrics;
- privacy-conscious artifact categories that exclude patient-level prediction
  and synthetic-episode tables by default;
- optional complete fitted-pipeline serialization as `joblib` or an MLflow
  sklearn model with a generated input schema.

The filesystem benchmark output remains authoritative. MLflow failures are
nonfatal when `tracking.strict` is false, which is the recommended setting for
large HPC arrays. SQLite initialization is serialized for concurrent workers;
for sustained high-concurrency arrays, use a shared MLflow server and a
database backend such as PostgreSQL.
