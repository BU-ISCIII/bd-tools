# BACTHECOM preprocessing

The canonical workflow reads the normalized SQLite database by default. The
same source-neutral feature rules can also be applied to an Excel-derived
merged cohort through the legacy merge/CSV adapter.

SQLite (default):

```bash
python DOC/bd-tools/bacthecom/preprocess/preprocess_pipeline.py \
  --input-path DOC/bd-tools/bacthecom/playground/db_bacthecom.db \
  --output-path ANALYSIS/01-PREPROCESS/sqlite_preprocessed.csv \
  --config-path DOC/bd-tools/bacthecom/preprocess/config/preprocess_bacthecom.yml
```

Excel-derived merged CSV (compatibility path):

```bash
python DOC/bd-tools/bacthecom/preprocess/preprocess_pipeline.py \
  --input-path ANALYSIS/01-PREPROCESS/00-data/merged_cohort.csv \
  --output-path ANALYSIS/01-PREPROCESS/merged_cohort_preprocessed.csv \
  --config-path DOC/bd-tools/bacthecom/preprocess/config/preprocess_bacthecom.yml \
  --run-label merged_cohort
```

The project interpreter is `/home/ppascual/micromamba/envs/bacthecom_env/bin/python`.
The pipeline dispatches `.csv` input to the compatibility adapter and all other
inputs to the SQLite loader. Shared transformations such as organism resolution,
consciousness, hepatopathy, mortality, and episode-duration targets live in
`preprocess_features.py` and are independent of the source format.

## Step 0: merge the raw hospital workbooks

Use the original XLSX exports for this workflow. They are the inputs used by
`playground/notebooks/cohort_preprocessing.ipynb`, and their reviewed culture
classifications are explicit companion inputs. The normalized SQLite database
has a different relational representation; equivalence of its ingestion,
selection rules and mappings to this notebook has not been established. The
merge script intentionally reads XLSX, not SQLite.

```bash
# Setup only: symlinks and both launchers; no data processing.
bash ANALYSIS/01-PREPROCESS/lablog

# Activate bacthecom_env, or set PYTHON_BIN=/path/to/python.
# Optional read-only validation: no CSV or audit files are written.
bash ANALYSIS/01-PREPROCESS/_00_merge_cohort.sh --check-inputs

# Build 00-data/merged_cohort.csv and its merge audit inside 01-PREPROCESS.
bash ANALYSIS/01-PREPROCESS/_00_merge_cohort.sh

# Run feature engineering and reporting in the next dated version folder.
bash ANALYSIS/01-PREPROCESS/_01_preprocess.sh
```

Each new preprocessing run contains exactly five output directories:
`cohort/`, `vr/`, `rs/`, `ryc/`, and `vh/`. Each contains the full CSV,
`*_filtered.csv`, `*_identifiers.csv`, `*_outcomes.csv`, schema, audit,
binary prevalence, processing logs, a `config/` snapshot and a `report/`.
The combined training table now lives at
`<run>/cohort/<run>_filtered.csv`. Existing run folders are unchanged.

Hospital subsets are selected before feature engineering, so audits, prevalence,
prevalence and reports describe that hospital only. Focus columns use the same
five configured major categories plus other across hospitals; use `cohort/` for pooled modelling. The same input and
configuration are used for all five scopes. The run-level `COMPLETE` marker is
written only after all five preprocessing/reporting jobs succeed.
For a standalone hospital run, pass `--hospital vr` (or `rs`, `ryc`, `vh`)
to `preprocess_pipeline.py` with CSV input. An absent hospital raises an error.

`lablog` links the four source XLSX files and four reviewed XLSX files into
`ANALYSIS/01-PREPROCESS/00-data`, retaining the review subdirectory structure.
The original files remain in `RAW`; an existing local database is left untouched.
Both stages default to `00-data/merged_cohort.csv`. Its merge audit is saved
alongside it. Existing outputs require explicit `--overwrite` to replace.
To use a different output/input path for both stages:

```bash
export MERGED_COHORT_PATH=/path/to/new/merged_cohort.csv
bash ANALYSIS/01-PREPROCESS/_00_merge_cohort.sh
bash ANALYSIS/01-PREPROCESS/_01_preprocess.sh
```

`merging_cohort.py` requires pandas, PyYAML and openpyxl. Its CLI accepts
`--raw-dir`, `--config-path`, `--output-path`, `--check-inputs` and `--overwrite`.
The merge launcher also accepts `RAW_DIR` (default: local `00-data`),
`PYTHON_BIN` and `MERGED_COHORT_PATH`. Setup reads the configured filenames
using Python/PyYAML; activate the environment or set `PYTHON_BIN` before running
`lablog`. `RAW_SOURCE_DIR` overrides the original `RAW` location used to create
symlinks; ordinary files at link destinations are never replaced.
`INPUT_PATH` still overrides the preprocessing stage's input when explicitly set.
The setup does not automatically merge data on every preprocessing run.

Edit `config/merging_cohort.yml` (linked as
`ANALYSIS/01-PREPROCESS/merging_cohort.yml`) to select workbook versions. It lists
exactly VH, RyC, RS and VR, their episode/treatment sheets, and four reviewed
`hemocultivos_clasificados_*.xlsx` files. HUSC is not included because it was not
one of the notebook's four merged cohorts. Reviewed classifications are required;
missing files or decisions fail instead of silently changing the cohort.

The merge implementation follows the notebook's same-day aggregation and
30-day gap rule: within the original admission, gaps of 1–30 days from the
immediately preceding retained, reviewed culture are follow-ups; gaps >30 days
create a new sparse episode with its culture date as episode admission date.
This is an adjacent-culture gap rule, not a window measured from the first
culture. `apply_gap_rule_after_review: false` can retain every reviewed culture
day when the review alone should define episode eligibility.

Several notebook weaknesses are corrected explicitly:

- Review decisions match culture identity. Where `_id_fila` disambiguates
  duplicate isolates, the source-row ID must also match patient, admission,
  culture date, culture ID where available, and organism. Reordering a review
  file is safe; mismatched source versions fail.
- Treatment joins use patient, admission, culture date and culture ID, with
  validated join cardinality. Organism/discharge discrepancies are audited as
  descriptive mismatches, not used to discard an identifiable treatment.
- RyC long treatments are pivoted per culture, never attached to every episode
  of the patient. Each slot retains one drug, ATC, route, start/end and duration;
  dates/numbers are not combined into unparseable semicolon strings.
- `fecha_antib_previo_*` becomes `fecha_inicio_antib_previo_*`, preserving VH
  antibiotic dates. Complete duplicate courses across isolates are collapsed.
- The first TOS/tos occurrence is `trasplante_organo_solido`, the second is
  cough `tos`, per the documented header order in all four sheets. Other
  duplicate/alias columns coalesce only when values do not conflict.
- Episode IDs include the hospital, so reused patient IDs cannot collide.
- VR defines the base schema. Extra antibiotic slots from other hospitals are
  retained by default, rather than truncated to VR's observed slot count.
  Missing and excluded columns are listed in the audit.

VH count columns use the notebook's explicit `_x1000` replacements. Sex/mental
status and booleans are normalized; unknown values remain missing. Configured
numeric fields support decimal commas and the notebook's `<LOD / sqrt(2)` rule.
Clinical bounds, engineered predictors and mortality targets remain the
responsibility of downstream preprocessing. No cohort-fitted IQR trimming or
imputation is performed. Existing raw derived mortality/duration fields are not
new targets; downstream preprocessing recomputes mortality labels from dates.

This is a reviewed adaptation of the notebook, not a promise of byte-identical
output: corrected treatment linkage, preserved transplant/cough fields, missing
value handling and hospital-qualified IDs can change the result. Same-day
clinical conflicts use the first nonmissing value and are counted by column,
as in the notebook; choose `clinical_conflict_policy: error` for strict review.
Conflicting numbered history slots fail rather than combine incompatible records.

The merge audit includes SHA-256 hashes of all eight input files, script and
configuration hashes, effective configuration, hospital row counts, reviews,
join diagnostics, duplicate handling, conflicts, invalid dates/numbers and
schema alignment. It accompanies the merged CSV; later preprocessing writes
its separate audit and schema.

```bash
python -m unittest discover -s DOC/bd-tools/bacthecom/preprocess -p 'test_*.py' -v
```

## Output contract

Each output has exactly one row per `episode_id`, in input order. Missing or
duplicate IDs fail validation. If the input lacks this column, an unambiguous ID
is generated from hospital, record, admission date and culture date. Duplicate
composite episode keys also fail; conflicting episode rows are never silently
merged or discarded.

| Output suffix | Contents |
| --- | --- |
| `.csv` | Full audit dataset, including source fields and results; **do not train on this file** |
| `_filtered.csv` | Identifiers first (`hospital`, `fecha_ingreso`, `record_id`, `fecha_hemocultivo`), then numeric predictors, mortality targets and episode-duration targets; no raw repeated slots |
| `_identifiers.csv` | `episode_id`, `record_id`, hospital, episode keys, row number and `patient_group` |
| `_outcomes.csv` | Episode ID, mortality targets, episode-duration targets and current microbiology/antibiogram results for target selection |
| `_schema.json` | Exact predictor, target, outcome and metadata lists; mappings and effective configuration |
| `_audit.json` | Validation, excluded columns, missingness, unknown mappings, row indices and episode IDs |
| `_binary_prevalence.csv` | Positive rows, observed rows and prevalence for every generated binary predictor |
| `_log_summary.csv`, `_log_detailed.json` | Inputs to the existing report generator |

Merged inputs may supply `hospital` or the older `hospital_cohort` name.
Preprocessing uses `hospital` as the canonical identifier in all new outputs.

Use `schema['predictor_columns']` for X, never every column in `_filtered.csv`.
The first four columns are retained for case tracing and listed in
`schema['identifier_columns']`; exclude them when training. Record IDs retain
leading zeros in the export; read them as strings when loading the CSV.
Choose one mortality target there, or join `_outcomes.csv` by `episode_id` to
select/construct an etiology or resistance target. Raw outcome strings require
an explicit target encoding for the intended task. Never include other outcomes
as predictors. `record_id`, `episode_id` and hospital are grouping metadata.
Split by `patient_group` to keep a patient's episodes in the same fold; hospital
can be used for held-out evaluation.

## Organism names and embedded resistance

Microbiology flags recognize the configured organism spelling variants, including
RyC's `Acinetobacter baumanii` and the supplied `Staohyloccus aureus` variant.
Explicit resistance annotations in organism names also contribute to phenotype
flags: SARM/MRSA or methicillin-resistant wording, BLEE, cefamicinase/AMPC,
carbapenemase markers, and MDR/XDR/Multi-R. Dedicated phenotype fields and embedded
annotations are combined by OR. Plain species names do not establish resistance;
negated, susceptible or uncertain annotations are not used as positive evidence.
Raw source names remain unchanged. The audit records recognized names and their
resistance labels in `organism_name_resistance_annotations` by culture context.
Historical and other-culture date eligibility still applies before aggregation.

VR's `Staphylococcus aureus MR` means MRSA, as confirmed by the data owner on
2026-09-24. The configured hospital/species rule sets MRSA from that organism
annotation and interprets a dedicated `MR` phenotype as MRSA when all organisms
in that slot are S. aureus. It does not set generic MDR from this alias. Mixed
species keep their unaligned phenotype codes; other hospitals/species retain
the existing mappings. Alias applications and unresolved bare-MR names are
included in the audit. Raw organism and phenotype strings remain unchanged.
Combined phenotype labels activate every matching group. Unclassified tokens
inside combinations, including VH's `ERNC` and `CR`, also activate `Other` and
are listed in `unmapped_phenotype_values`; their clinical meanings are not guessed.

Source interpretation confirmed by the data owner on 2026-09-29: generic
`microorganismo` in `Hoja1` describes the current infection (`infec_*`), whereas
`microorganismo` in `tratamiento_previo` (RyC) or
`tratamiento_antibiotico_previo` (VH/VR) describes previous infection
(`prev_infec_*`). Matching organism labels across those sheets do not override
this source interpretation. The explicit `microorganism_episodio_previo_*`
columns in VR's `Hoja1` are also historical and are combined with treatment-sheet
history. RS has no configured previous-treatment sheet.

Treatment-sheet history joins on patient, admission, culture date and culture ID;
these identify the parent episode, not the date of the historical infection.
Organism/phenotype pairs repeated across antibiotic rows contribute once per
parent culture. Their history dates remain unknown; current-culture dates and
antibiotic dates must not be substituted. Organism indicators use OR across
eligible historical slots and count index episodes, not unique prior infections.
Missing history remains missing. Saved v6 outputs predate this treatment-sheet
history mapping and require rebuilding from XLSX to include it; rerunning only
the feature step on the old `merged_cohort.csv` is insufficient.

## Previous infections

All numbered history slots are merged into organism, resistance and source
indicators. Exact organism names include `prev_infec_Escherichia_coli`,
`prev_infec_Klebsiella_pneumoniae`, `prev_infec_Pseudomonas_aeruginosa`,
`prev_infec_Staphylococcus_aureus`, `prev_infec_Enterococcus_faecium`,
`prev_infec_Acinetobacter_baumannii`, `prev_infec_Enterobacter` and `prev_infec_Other`. Mixed organisms may activate
multiple columns. `prev_resist_BLEE`, `prev_resist_AMPC`, `prev_resist_CARB`,
`prev_resist_MRSA`, `prev_resist_MDR` and `prev_resist_yes_no` summarize
resistance. MDR requires an explicit source label; it is not inferred by counting
resistant drugs. Missing organism inputs remain NaN. Resistance indicators use zero for
undetected labels when eligible organism or phenotype evidence exists; otherwise
they remain NaN. The documented RYC exception applies to infection and antibiotic
history indicators. No coverage predictors are created.

Previous infection focus is unavailable: no `prev_foco_*` features are generated.
Previous specimen types are not interpreted as infection focus.
`prev_infec_num_slots` counts occupied eligible history slots, including source-only,
resistance-only or date-only slots; it cannot deduplicate undocumented clinical
events. `prev_infec_yes_no` indicates at least one such slot.

`prev_infec_dias_desde_ultima` uses the latest valid date strictly before culture.
Known same-day/future historical records are excluded. Undated records explicitly
labelled previous are retained for presence/count summaries and counted in the
audit; they cannot contribute to recency.

## Previous antibiotics

Drug names and ATC-only records from all slots, including slot 27, map first to
the detailed family mappings and BACTHECOM extensions in the `domain` section of
`config/preprocess_bacthecom.yml`, then through `antibiotic_family_groups`.
The original MEPRAM mappings are embedded in this YAML, with no runtime import
from MEPRAM. Each run snapshots the mappings together with its other settings.
Existing project family assignments are preserved. Names, aliases and exact ATC
codes are normalized; semicolon lists are supported. Ambiguously aligned ATC and
name lists are not paired by guesswork.

Every run emits these 12 binary columns, even if no exposure occurs:

- `prev_antib_Penicilinas`
- `prev_antib_Cefalosporinas`
- `prev_antib_Carbapenemas`
- `prev_antib_Aminoglucosidos`
- `prev_antib_Quinolonas`
- `prev_antib_Glicopeptidos_lipopeptidos`
- `prev_antib_Macrolidos_lincosamidas`
- `prev_antib_Tetraciclinas`
- `prev_antib_Antifungicos`
- `prev_antib_Antituberculosos`
- `prev_antib_Otros_antibacterianos`
- `prev_antib_Otros_no_clasificados`

One qualifying exposure sets its family to 1; otherwise it is 0. This means
recorded evidence, not confirmed absence. Unknown drugs/families use
`Otros_no_clasificados` and are audited. Medications outside this taxonomy may
also appear there; consult the exported drug-to-family map.

`prev_antib_yes_no`, `prev_antib_num_exposiciones` and
`prev_antib_num_familias` summarize exposure. Repeated courses count separately;
a semicolon-separated drug list counts each entry. A record with dates/duration
but no drug identity counts as one unclassified exposure. Route-only fields do
not establish an identifiable exposure and raw route slots are removed.

The internal antibiotic recency calculation uses each course's prior end date, falling back to a
valid prior start, then selects the latest date. Ends preceding starts are not
used. Same-day/future starts are excluded from history. Undated previous records
are retained and counted in the audit; recency stays missing
if no valid prior date exists. All raw antibiotic dates, names, ATC, durations
and routes are absent from the modelling table.

## Clinical summaries and leakage controls

`carga_dispositivos` sums the six configured binary device indicators. Missing
or invalid indicators leave the total missing rather than understating burden.
Continuous vital signs remain available alongside the following configurable
research indicators:

| Feature | Default rule |
| --- | --- |
| `taquicardia` | Heart rate >100 |
| `taquipnea` | Respiratory rate >=22 |
| `hipotension` | Systolic pressure <=100 |
| `hipoxemia` | Oxygen saturation <90% |
| `hipotermia_hipertermia` | Temperature <36 or >38 |

These cutoffs are editable in `merged_csv.clinical_features`, not diagnoses.
Missing vital signs produce missing binary indicators. Fractional saturation is
converted to percent first. Invalid age/saturation and configured negative lab
values become missing. Decimal commas and Spanish/English binary values are
normalized. Unconfigured text predictors fail validation. Child-Pugh is encoded
as A/B/C; configured categorical variables use one-hot encoding. Missing or
unresolved categories produce NaN across their encoded columns, with no
`__missing` or `__unknown` column. Entirely missing categorical features are
retained as an all-NaN column.

With `merged_csv.microbiology.include_current_results: true`, current hemoculture
results are assumed available at prediction. The filtered table includes mapped
organism indicators (`infec_Ecoli`, `infec_Kpneumoniae`, `infec_Paeruginosa`,
`infec_Saureus`, `infec_Enterococcus_faecium`, `infec_Acinetobacter_baumannii`,
`infec_Enterobacter`, and `infec_Other`), resistance indicators
(`resistant_BLEE`, `resistant_AMPC`, `resistant_CARB`, `resistant_MRSA`,
`multiresistant`, `resistant_Other`, `resistant_any`) and result-coverage summaries.
Raw organism/phenotype strings remain in audit/outcomes; numeric mapped columns
are the predictors. Mappings are in `merged_csv.microbiology.organism_patterns`
and `phenotype_patterns`. Set `include_current_results: false` when predicting
those microbiology outcomes themselves or predicting before their availability.
Other-culture results remain audit-only in either mode.

Historical specimen fields support history presence only, never infection-focus
features. Stale `prev_foco_*` and legacy `foco_prev_*` input columns are removed before CSV processing.
Edit the source YAML in `DOC/bd-tools/bacthecom/preprocess/config` (also linked from
`ANALYSIS/01-PREPROCESS`), not a past run's configuration snapshot. Changes apply
to the next lablog run and do not rewrite existing datasets.

Mortality, discharge information, ICU outcomes/duration, focus-control outcomes
and raw dates remain excluded from predictors. Baseline clinical fields are
assumed available because collection timestamps are not provided. Fit imputation,
scaling and feature selection inside training folds; continuous missing values
are retained.

Current microorganism validation uses the 68-entry `Bacterias` vocabulary from
`RAW/listado_bacterias.xlsx`, configured under
`microbiology.valid_microorganisms`. Resistance suffixes are ignored for the
validation match; rows with non-empty unrecognized microorganism values are
excluded and reported in the audit. Missing microorganism values are retained
for negative or undetermined cultures.

Mortality targets retain the existing any-death and inclusive day 0–14/0–30
windows from admission (`mortalidad_any`, `mortalidad_14_dias`, and
`mortalidad_30_dias`). A documented death date overrides a negative
flag; unknown death status stays missing. Invalid death dates or death before
culture fail validation.

Episode duration is exported in days as `duracion_episodio_ingreso` (admission
to endpoint) and `duracion_episodio_hemocultivo` (selected hemoculture to
endpoint). The endpoint is `fecha_mortalidad` when present, otherwise
`fecha_alta`. The supplied `duracion_hospitalizacion` is also retained as a
numeric regression target. These duration columns are outcomes and are always
excluded from predictors. `foco_controlado` and `foco_controlable` remain
available as predictors. If a hemoculture occurs after the episode endpoint,
only the affected duration target is set missing and the count is recorded in
the preprocessing audit.

## Validation and reporting

The audit reports generated feature and removed source-column counts, prevalence
of every generated binary predictor, unique episode counts, and rows with unknown
antibiotic mappings or unclassified infection/antibiotic history. Row indices are
zero-based; matching episode IDs are exported alongside them.

```bash
python -m unittest discover -s DOC/bd-tools/bacthecom/preprocess -p test_feature_engineering.py -v
```

Prepare the symlinks and combined launcher, then run it when ready:

```bash
bash ANALYSIS/01-PREPROCESS/lablog       # Setup only; no processing.
# Activate bacthecom_env first, or set PYTHON_BIN.
bash ANALYSIS/01-PREPROCESS/_01_preprocess.sh
```

`lablog` creates relative symlinks to the configured XLSX inputs in `00-data`,
and to preprocessing/reporting scripts and their
configs in `DOC/bd-tools/bacthecom/preprocess`, and generates executable
`_00_merge_cohort.sh` and `_01_preprocess.sh`. Existing ordinary files at symlink locations are protected.
The `_00_merge_cohort.sh` launcher builds the merged CSV first.
The `_01_preprocess.sh` launcher runs preprocessing followed by reporting; there is no
separate `_02_report.sh`.

Each launch creates `YYYYMMDD_bacthecom_vN`, using today's date and the next
version across all existing run dates. For example, after v5 the next folder is
`20260922_bacthecom_v6` on 22 September 2026. Pass `bacthecom_vN` explicitly to
choose a version. Existing directories are never overwritten. Configuration
snapshots, execution logs, datasets, validation files and the report are stored
inside the run folder. `COMPLETE` marks success; `FAILED` records a failed run.

Environment overrides: `PYTHON_BIN`, `RUN_DATE=YYYYMMDD`, and `INPUT_PATH`.
Both scripts support `--help`. Check syntax without processing data using
`bash -n ANALYSIS/01-PREPROCESS/lablog ANALYSIS/01-PREPROCESS/_01_preprocess.sh`.

`preprocess_report.py` and its imported `build_summary_excel_file.py` remain in
use. The unused `compare_preprocessed_csvs.py` cross-project comparison helper
was removed. Predictor exclusions now live in YAML; the deleted external drop
list is no longer required.

## Code layout

| File | Role |
| --- | --- |
| `merging_cohort.py` | Raw XLSX merge, reviewed episodes and merge audit |
| `test_merging_cohort.py` | Synthetic workbook, join and integration checks |
| `preprocess_pipeline.py` | CLI, configuration, logging, CSV dispatch and supported SQLite processing |
| `preprocess_merged_csv.py` | Merged-cohort feature engineering, validation and exports |
| `preprocess_report.py` | Report tables, plots and Markdown |
| `build_summary_excel_file.py` | Excel export and profiling helpers imported by the report |
| `test_feature_engineering.py` | Synthetic regression tests; not executed during cohort processing |
| `config/preprocess_bacthecom.yml` | Pipeline settings, detailed antibiotic family mappings and domain constants |

All remaining Python modules have active callers or provide regression coverage.
Unused legacy antibiotic/antibiogram transformations and helpers were removed
from the pipeline; current CSV transformations and supported SQLite processing
remain separate. Keeping report and Excel helpers separate avoids coupling
feature engineering to plotting/export dependencies.

## Clinical report plots

Edit `feature_categories` in `config/preprocess_bacthecom_report.yml` to map
features using ordered wildcard patterns (first match wins). Categories cover
demographics, comorbidities, functional status, symptoms/signs, focus/severity,
laboratory, healthcare exposure, devices, previous infections, previous
antibiotics, current microbiology, other cultures, outcomes and identifiers.
Unknown names retain their stage category when available, otherwise Unmapped.

Reports now export horizontal category counts, 100% stacked completeness bands,
the most-missing predictors, and small missingness panels per clinical category.
Clinical plots are saved as PNG and editable SVG. `clinical_plots` controls how
many features are labelled. The full mapping is in `tables/feature_categories.csv`;
complete predictor missingness is in `tables/predictor_missingness.csv`. The same
categories populate the Excel summary. Counts compare audit and filtered tables;
missingness plots use schema predictors only, with targets shown separately.

Updates apply to future lablog runs. Existing run configuration snapshots remain
unchanged; to regenerate an older report with the new categories, pass the
current source report YAML explicitly and choose a new report output directory.

## Organism vocabulary, history windows and selected absence defaults (v0.8)

The fixed organism vocabulary is E. coli plus the six ESKAPE groups:
Enterococcus faecium, Staphylococcus aureus, Klebsiella pneumoniae,
Acinetobacter baumannii, Pseudomonas aeruginosa and Enterobacter spp.
See [ESKAPE definition](https://pubmed.ncbi.nlm.nih.gov/23458769/).
All remaining positive organism labels map to Other, including E. faecalis,
Candida and non-ESKAPE Enterobacterales. Missing/negative organism fields do not
activate Other. Each positive isolate activates a group; mixed cultures activate
multiple groups. This is multi-hot encoding, with every configured group emitted
even when absent from a run. Groups are not learned from cohort frequencies.
Edit `merged_csv.microbiology.organism_patterns` to change the vocabulary.

`history_windows_days: [30, 90]` produces `prev_infec_30d_yes_no`, `prev_infec_90d_yes_no`,
`prev_infec_30d_counts`, `prev_infec_90d_counts`,
`prev_antib_30d` and `prev_antib_90d`. Windows are inclusive days 1–30/1–90
before culture. A dated recent record gives 1. No recorded eligible history
leaves the window missing. A history whose known dates are outside the window gives 0 only if there are
no undated records; otherwise the window is unknown. Continuous recency remains
available; antibiotic duration summaries are separate exposure measures.

No missingness, unknown-date, coverage or absent-history indicators are
generated. Existing `dias_desde_*` fields stay missing when no valid date
exists; zero is never used as a fictitious date. The audit reports absent-history
and undated-history counts separately. Counts of recorded events remain counts.

Hospital admission is distinct from infection or antibiotic exposure. There is
no mean previous-admission variable. `prev_hospit_30d` uses the reported
previous-month flag (an approximation to 30 days), or zero when the year flag is
negative and the month flag missing. `prev_hospit_90d` is 1 when the month flag
is positive and 0 when the year flag is negative; otherwise it is unknown.
Month-positive/year-negative conflicts produce unknown windows and are audited.
Exact 90-day admission indicators require previous-admission dates or a source
90-day question; they cannot be reconstructed from a positive yearly flag.

Preprocessing preserves per-feature missingness, including `paciente_residencia`,
except for the explicitly documented clinical rules. CSV blanks represent NaN.
Missingness filtering and imputation are handled downstream, inside the
benchmarking workflow.

`inmunosupresion` and `sonda_urinaria` normalize `true`/`yes` to 1,
`false`/`no` to 0, and preserve missingness. The source admission area
(`area_hosp`) is represented by `uci_admission`, `general_admission`, and
`urgencias_admission`; all three remain missing when the source area is absent.

### Microorganism and phenotype trace audit

Merged-CSV preprocessing automatically writes `*_microbiology_audit.csv` after
processing, referenced by `microbiology_trace` in `*_audit.json` together with
the applied microbiology configuration. Each episode/source slot records original
merged-CSV values, cleaned and normalized values, hospital-specific phenotype
corrections, mapped labels, resistance annotations extracted from organism names,
and unmapped tokens. Episode identifiers, source columns and zero-based input
record numbers permit tracing back to the merged CSV, including hospital subsets.
Timing eligibility and predictor-context inclusion are separate from mapping:
excluded and missing slots remain auditable. Raw organism names are preserved;
classification into groups is recorded separately. Upstream workbook changes
remain the responsibility of the merge audit.

Previous-history exports use `prev_infec_*` for organisms, `prev_antib_*` for
pooled antibiotic exposure groups, and `prev_resist_*` for the existing resistance
phenotypes. `prev_resist_yes_no` summarizes documented prior resistance; these
phenotypes are not individual-drug susceptibility results.

`foco_desconocido` is recomputed in full and filtered CSVs: 1 for an explicitly
unknown focus, or for missing focus with `fiebre=1`; 0 for a known focus. Missing
focus without documented fever stays missing. Existing source flags are replaced.

All generated history summaries use the same prefixes as their indicators:
`prev_antib_*`, `prev_infec_*`, and `prev_hospit_*`. Presence flags use
`prev_antib_yes_no` and `prev_infec_yes_no`. `prev_infec_num_slots` counts
occupied eligible source records, not necessarily unique infections.
Raw workbook fields keep their source names for merge compatibility.

The stages retain separate responsibilities: merge validates source workbooks and
assembles episodes; preprocessing derives features; reporting summarizes outputs.
The merge reuses one open workbook for its episode and treatment sheets. Hospital
preprocessing selects rows before column cleaning, preserving original CSV row
numbers for auditing. The report passes loaded logs and filtered column names
to the Excel summary helper; standalone Excel generation still reads its inputs.

For RYC episodes without any recorded prior treatment or infection history,
all `prev_*` indicators, counts and windows default to zero, including infection,
resistance and missing admission windows. Observed admission flags are preserved.
This owner assumption also applies to older merges without match metadata.
Elapsed-day measurements remain missing; recorded incomplete histories and other
hospitals retain missingness.

For RYC, previous antibiotic end dates proxy unavailable previous culture dates.
For VH, the recorded `fecha_antib_previo_N` dates (normalized to
`fecha_inicio_antib_previo_N`) serve as the proxy. The proxy derives
`prev_infec_30d_yes_no`, `prev_infec_90d_yes_no`, and their `_counts` counterparts. Only dates strictly
before the index culture qualify; the windows include days 1–30 and 1–90.
Known culture dates take priority; proxy dates are used when none are available.
Counts reflect distinct dated records and are estimates of infections, not verified infection counts.
Independent treatment and microbiology slot numbers are never paired, and drug
exposure does not imply an organism or resistance phenotype. Proxy usage is audited.

`somnolencia_estupor_coma` is always binary: documented somnolence, stupor or coma
(and existing positive binary values) become 1; normal, similar normal descriptions,
and missing values become 0 under the owner's requested assumption.

`cancer_yes_no` uses the available `neoplasia`, `neoplasia_tratamiento_activo`,
`neoplasia_solida_metastasica`, and `neoplasia_solida_no_metastasica` fields.
Any 1 gives 1; all available fields 0 gives 0; otherwise it remains missing.
Both CSV and legacy SQLite preprocessing use the same calculation; stale
`has_cancer`/`cancer_yes_no` input flags are recomputed as `cancer_yes_no`. It is included in full and filtered exports and
classified as a comorbidity in reports.

The five most frequent known foci (urinario, biliar, intraabdominal,
cateter_venoso and pulmonar) retain their `foco__*` columns. All smaller known
foci activate `foco_other`. These levels are fixed in configuration across hospitals.
Focus encoding is mutually exclusive: a known focus activates its corresponding
column and sets the other focus columns to zero. When `foco_desconocido=1`,
all named focus columns are zero, including fever with a missing focus.
Missing focus without fever evidence remains missing.

Resistance indicators are zero for undetected labels when eligible organism or
phenotype information exists. With no eligible records they remain missing,
except for the RYC absent-history assumption above. Explicit
resistance annotations in organism names still contribute positive evidence.
Zero means not detected, not proven susceptible. Known future historical records
remain excluded.

The audit records `missing_clinical_source_columns` so an absent configured
input is distinguishable from missing values within an existing column. Invalid
clinical comparison rules fail explicitly instead of silently producing zeros.

For hepatopathy, missing `hepatopatia_ligera` and
`hepatopatia_moderada_o_grave` values are filled with zero.
`hepatopatia_yes_no=1` when either flag is 1, otherwise 0. Both CSV and legacy
SQLite preprocessing share this rule. Full and filtered CSVs contain the
normalized severity flags and the combined indicator.

Removed model features: Child–Pugh, antibiotic total/mean/max duration, days since
last antibiotic, and `prev_resist_Other`. Unknown historical phenotypes remain
visible in microbiology audits. Antibiotic 30/90-day windows remain available.

`feature_categories.csv` includes a `type` column: `binary`, `categorical`,
`continuous`, `discrete`, `datetime`, `identifier`, or `unknown`. Schema semantics
take precedence over observed values; all-missing undeclared fields are unknown.

`prev_infec_dias_desde_ultima` is retained in the full CSV for auditing only; it
is excluded from `filtered.csv` and predictor metadata. It measures days from
the latest eligible prior infection to the current blood culture, and drives
`prev_infec_30d_yes_no`/`prev_infec_90d_yes_no` (inclusive days 1–30/1–90). Same-day/future
records are excluded. Undated history prevents a confident zero, while a dated
positive within the window wins. No eligible history leaves the windows missing.


## Episode identity

The row identifier is `episode_id`, built in this order from `record_id`,
`fecha_ingreso`, `fecha_hemocultivo`, and `hospital`. Example:
`001|2026-01-01|2026-01-03|VH`. Record IDs retain leading zeros; dates use
ISO calendar dates and hospitals are trimmed and uppercased. Components use
percent escaping so embedded pipes cannot cause collisions. Missing keys,
invalid dates and duplicate episode tuples fail validation; row numbers are
never appended to conceal duplicate episodes.

Preprocessing rebuilds the identifier from the final episode keys and exports
it in the full/filtered CSVs, identifier sidecar, outcomes and trace files.
The schema marks it as `row_id_column` and excludes it from predictors.
Benchmark and training readers derive it for older CSVs containing the four
key columns; a supplied inconsistent identifier requires regenerated preprocessing.
Benchmark prediction files and training split/CV/prediction files carry
`episode_id` alongside the compatibility `row_index` column.
Patient-grouped training still uses `record_id`: repeated episodes belonging
to one patient must stay in the same split. `episode_id` is never a predictor.

Existing versioned preprocessing datasets and completed model outputs are not
rewritten by this code change. Run the normal preprocessing launcher for a new
version to materialize the column in its filtered CSVs and sidecars.
