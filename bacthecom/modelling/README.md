# BACTHECOM benchmark training

This package prepares and trains full-data models from top-ranked direct
benchmark runs. `cli.py` defines all user-facing arguments and dispatches to
the training, preparation, HPC and prediction workflows. The other modules
provide data handling, pipeline construction, grouped RFECV, Optuna search,
reporting, plotting and inference helpers.

The package layout is:

- `cli.py`: defines all command-line arguments and dispatches each workflow.
- `prepare_from_benchmark.py`: build a training config from the benchmark handoff.
- `prepare_hpc.py`: generate Slurm launchers; it never submits jobs.
- `training.py`: validate and train configured runs.
- `data.py`, `model_pipeline.py`, `rfecv.py`, `optuna_search.py`: training components.
- `reporting.py`, `plotting.py`, `inference.py`: run outputs and prediction.

From `ANALYSIS/04-TRAINING`, run:

```bash
bash lablog
```

With no arguments, `lablog` finds the newest prepared run in
`ANALYSIS/03-ML_BENCHMARK`. It reuses the matching training export when one
exists; otherwise it collects the run and exports the top models first. It then
generates launchers in that export folder without submitting jobs. To choose a
different patient grouping column, set `GROUP_COLUMNS` before running it, for
example `GROUP_COLUMNS='hospital patient_id' bash lablog`.

The explicit workflow is:

```bash
cd ANALYSIS/03-ML_BENCHMARK
bash _05_export_models.sh RUN_FOLDER
cd ../04-TRAINING
bash lablog --benchmark-export EXPORT_FOLDER --group-columns record_id
```

Inside the generated export folder, edit `training_config.json` and
`hpc_config.json`, then run `bash lablog` to regenerate launchers.
`bash _00_validate.sh` submits validation-only jobs; `bash _01_run_models.sh`
submits the training array. Both use Slurm. Setup itself does not train or
submit jobs.

Training preserves each benchmark run's hospital filter, feature view,
imputation, missingness scenario, model and parameter overrides. If a run has
no missingness cutoff recorded, training defaults to dropping features with
more than 50% missing values. A cutoff explicitly recorded as `null` is
preserved. RFECV and Optuna use only the development partition and five
patient-grouped folds. Binary targets use average precision; continuous
targets use mean absolute error.

New configs use RFECV steps that remove half the remaining features and one
permutation repeat per step to limit repeated model fitting. This makes the
feature path coarser and its importance estimates noisier than a 25% step with
three repeats; adjust `rfecv.step_fraction` and `rfecv.permutation_repeats` when
that extra resolution is needed. `training.timeout_seconds` limits Optuna only.
The default Slurm array throttle is
eight simultaneous runs and can be raised in `hpc_config.json` to match the
cluster's available CPUs and memory.

Patient IDs default to `record_id`. Supply multiple columns when patient IDs
are only unique within a hospital. Do not use `episode_id` as a patient group.

Binary runs report operating points at a fixed 0.50 cutoff and at thresholds
selected from development out-of-fold probabilities, including the Youden
index (sensitivity + specificity − 1). The independent test cohort is never
used to select a threshold; test metrics use the frozen development-derived
thresholds. Youden is an additional operating point, not a guaranteed
performance improvement; compare its sensitivity and specificity with the
fixed cutoff and choose based on the intended clinical use.

For benchmark handoffs, each selected binary configuration is expanded into an
uncalibrated and a calibrated training run. Both variants use the same selected
features, preprocessing, and benchmark hyperparameters; calibration uses
`CalibratedClassifierCV` with sigmoid calibration and three internal folds by
default. Calibration is evaluated separately and does not replace the
uncalibrated model unless downstream model selection explicitly chooses it.

The classical evaluation design first creates a patient-disjoint 30% test
holdout, stratified as closely as possible by hospital and target. The
remaining 70% development set is used for five-fold grouped CV, RFECV,
Optuna, threshold selection and calibration. The final model is refit on the
entire development set and evaluated once on the untouched test set.

Training plots are split into `plots/training/` (development grouped-CV
predictions; useful for model selection but not an independent estimate),
`plots/test/` (the independent holdout estimate), and `plots/in_sample/`
(final-model predictions on development rows used for fitting). There is no
nested-CV plotting scope in the classical workflow.

Each completed run writes `full_model.joblib`, development and test
predictions, the immutable development/test assignment, grouped Optuna trials,
RFECV histories, plots, sampled row-level SHAP values and a summary under
`01-training/`. SHAP artifacts are grouped under `predictions/shap/`:
`shap_development/`, `shap_validation/` (the development OOF row set), and
`shap_test/` (the untouched holdout). Each split contains `shap_values.npz`
(row-level values), `shap_features.csv` (aligned transformed features and
target), `shap_matrix.csv` (a directly plottable row-by-feature matrix),
`shap_importance.csv` (mean absolute values), and `shap_metadata.json` (split,
sample sizes, feature order and status). Up to 1000 eligible rows are explained
against a background sample of up to 100 rows. A SHAP compatibility error is
recorded in metadata and prevents the run from being marked complete.
Grouped validation writes hospital, patient-group and event counts to
`predictions/fold_balance.csv`. Fit-specific preprocessing
directories under `predictions/preprocessing_audit/` record sorted feature
missingness, correlation pairs and dropped-feature decisions, imputation
details, IQR bounds and row-level outlier values with the resulting model input.
Missingness and IQR records distinguish fit rows from their validation rows.
RFECV checkpoints each completed feature step and grouped fold. Retrying an
incomplete run resumes those checkpoints and the SQLite Optuna study; do not
launch two workers for the same run directory at the same time. Progress logs
include local timestamps for every Optuna trial and RFECV fit/importance stage,
so long fitting steps can be distinguished from a stalled worker.
In-sample predictions are produced by the final model on development rows it
was fit on. Use `oof_predictions.csv` for development-CV diagnostics and
`test_predictions.csv` for the single independent performance estimate. To
predict from a raw CSV:

```bash
PYTHONPATH=DOC/bd-tools python -m bacthecom.modelling.cli predict \
  --run-dir PATH_TO_COMPLETED_RUN --data cohort.csv --output predictions.csv
```

Benchmark selection used this same cohort, so these outputs are development
artifacts rather than an independent external evaluation.

Prediction applies the run's hospital filter and emits only matching rows.
The CSV includes the original `row_index` and available patient/episode
identifiers so predictions can be joined back to the source data.
# MLflow tracking

Full-data training runs use the shared `bacthecom.tracking` adapter. The
`tracking` block in `config/training_config.json` controls the MLflow
experiment, tracking URI and artifact logging. Existing model directories,
JSON summaries, predictions and SHAP outputs remain unchanged and are also
uploaded as MLflow artifacts.
