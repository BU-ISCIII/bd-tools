# Production workflow

Run these steps from `DOC/bd-tools` in the modelling environment. Reusable candidate preparation, result collection, model selection, refitting and export
implementations live here. Workspace launchers separate `04-EVALUATION` (selection)
from `05-PRODUCTION` (fixed-union refit, metrics, plots and export).

```bash
# Existing preprocessing runs: extract the relational map from their audit log.
python -m mepram.production.feature_map PREPROCESS_log_detailed.json feature_map.json

python -m mepram.production.prepare_candidates \
  mepram/modelling/config/benchmark_model_runs.yml NEW_EXPERIMENT \
  --database BENCHMARK_INPUT.csv --feature-map feature_map.json --budgets 10 20 30
bash NEW_EXPERIMENT/run_candidates.sh
python -m mepram.production.collect_results NEW_EXPERIMENT/runs inventory.json
python -m mepram.production.select_model inventory.json selected.json --target sepsis --tolerance 0.01
python -m mepram.production.export_model selected.json NEW_BUNDLE --sample inputs.csv
```

Preparation writes a manifest and sequential launcher; it does not submit jobs.
Each candidate has separate outputs and an Optuna database, with 1,000 tuning trials
by default. Existing experiment directories and bundles are protected from overwrite.
Use `--stage` to restrict manifest stages and `--trials` to change tuning effort.

## Original clinical variables

New preprocessing runs also write `<prefix>_feature_map.json` alongside their audit
logs. The JSON contains `transformed_to_original`, `original_to_transformed`, and
transformation evidence in `relations`. Review the audit-derived map before treating
it as a clinician questionnaire: joins, patient identifiers used to derive history,
and composite scores may require clinical interpretation. The map describes recorded
data dependencies, not automatically the wording or number of clinical questions.

With `--feature-map`, a budget of **20 counts up to 20 original variables**, which
can retain more than 20 model columns. Within each training fold, fit SHAP ranking
on the available transformed predictors, sum mean absolute SHAP contributions by
original variable, and keep the highest ranked originals. Shared contributions are
divided equally among dependencies. Retain every available column whose dependencies
are all selected. Composites can result in fewer than the requested number of
originals. Missingness/correlation filters still apply before ranking.

This grouped SHAP selection is distinct from recursive elimination of individual
columns. It fails explicitly if SHAP or lineage is unavailable. It does not reuse
holdout importance. The additional all-feature candidate disables selection.
`--budget-unit transformed` explicitly restores the previous individual-column
SHAP RFECV budgets without a feature map.

Training writes a fitted `feature_map.json`, original-variable ranking and original
feature counts. Fitted one-hot encodings, numeric bins, missing indicators and model
column sanitization are traced to their inputs. Inventory reports original counts,
model-column counts and required API input counts separately. Export checksums and
includes the fitted map when present.

**The original-variable budget limits selected predictor dependencies, not API input
requirements.** The saved preprocessing still requires its training input schema;
KNN imputation can also depend on other columns. A questionnaire limited to 20 fields
requires a further restriction/refit experiment with preprocessing fitted only on
those fields. Do not remove columns from an already fitted API pipeline.

## Selection and export

Direct-model selection uses development `cv_average_precision`. Within the
specified AP tolerance, prefer fewer original variables for mapped runs (fewer model
columns for legacy transformed budgets), then higher AP and stable path order.
Candidates must share cohort, patient split and CV assignments. Mixed budget units
are rejected. Tuning CV is a development estimate, not independent validation.

The four-component workflow in `evaluate_targets` selects a compatible shared gate
and two subtypes using mean final-cascade holdout AP; conditional subtype AP does not
rank cascades. These holdout scores are reused for selection, not independent validation.
Legacy runs without complete development scores and fitted prediction pipelines
require fresh supported training.

Export preserves the evaluated fitted model without refitting. It verifies artifact
checksums and reloaded predictions on the sample CSV; patient rows are not bundled.
The bundle includes metadata, contract, provenance, summary, frozen selection,
package snapshot and checksums. Install matching `mepram` source and compatible
packages in the API environment. Use trusted joblib artifacts.

```python
model = joblib.load("NEW_BUNDLE/model.joblib")
probabilities = model.predict_proba(input_dataframe)
labels = model.predict(input_dataframe)
```

Detailed plotting/reporting remains in `mepram.modelling.plot_results` and
`mepram.modelling.report_results`.

## Fixed union after four-component selection

`mepram.production.refit_union` provides `prepare`, `train`, and `evaluate` actions.
Use `ANALYSIS/05-PRODUCTION/lablog` and its numbered launchers for the complete flow.
Preparation freezes the union of each selected component's top-20 original fields,
filters the analytical CSV through complete lineage dependencies, and retains
training-only support columns. It validates data, configuration and selection hashes.
Training reruns Optuna and SHAP RFECV through `modelling.py` within the frozen union,
using selected model parameters as starting points for tuning. Preprocessing and
thresholds are fitted anew with a retained holdout. One fitted
gate is reused by both cascades. Evaluation and export consume only these new runs.
