# BactHeCom exploration

This package is the software-facing entry point for the exploratory analyses
in `ANALYSIS/02-EXPLORATION`. The Python and Slurm scripts in this directory
are symlinks to those canonical analysis scripts, so there is one source of
truth and existing analysis output paths remain unchanged.

Python analyses can be run as modules from the `bd-tools` package root:

```bash
python -m bacthecom.exploration.eda_target_hospital_analysis
python -m bacthecom.exploration.hospital_predictability_variant_comparison
python -m bacthecom.exploration.qcut_outliers_analysis
python -m bacthecom.exploration.treatment_empirico_timing_analysis
```

The hospital predictability Slurm launcher is available as
`run_hospital_predictability.sbatch`.
