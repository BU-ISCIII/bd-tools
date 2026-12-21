
## Publication plots from completed training

Run `python -m mepram.modelling.plot_results --run-dir PATH`. PATH can be a
single legacy or benchmark run, a clinical-area folder, or the training root.
The `_02_plots.sh` launchers in each training area accept additional options:
`bash _02_plots.sh --format both --dpi 600 --top-n 20`.

The default writes 300-dpi PNG and vector PDF under each run's `plots/`:

- `performance/publication_panel`: binary ROC, precision–recall, quantile-binned
  calibration with Brier score, and a confusion matrix with counts and row percentages.
- `performance/*_probability_density`: positive-class probability KDEs split by
  observed class, with the saved decision threshold marked by a dashed line.
- Existing individual ROC/PR, confusion and per-class metric figures, including
  one-vs-rest curves for multiclass results.
- Separate `stage1/target_*/` and `stage2/target_*/` figure folders. Final
  cascade figures are written at the run-level plots directory and are labelled
  as the final cascade in their titles. Stage 2 uses the predicted-gate-positive
  holdout; the final cascade uses the full endpoint holdout. The infection gate
  is identified from target metadata.
- `staged_metrics`: descriptive gate/subtype/cascade scores with explicit cohort
  labels and a companion CSV. These cohorts and targets are not interchangeable.
- `training_feature_importance`: top fitted features from `feature_importance.csv`.
  Saved SHAP explanations remain separate and are plotted per available output class.
- JSON/YAML manifests plus calibration-point CSVs for reproducing the figures.

Plotting reads saved predictions and tables without loading fitted models or changing
training artifacts. `--prepare-artifacts` explicitly opts into legacy artifact
backfilling and requires compatible training dependencies. `--output-dir` redirects
figures while retaining run-relative folders when multiple runs are discovered.
Plots describe evaluation after benchmark selection, not independent validation;
calibration panels show observed quantile-bin fractions without confidence intervals.
