# MEPRAM package architecture and naming standard

This document defines the stable vocabulary for the MEPRAM modelling package.
It is a compatibility layer: existing analytical target columns and trained
artifact directories remain readable, while new code and publication outputs
should use the canonical names below.

## Clinical modules

MEPRAM has three clinical modules:

| Module | Scope | Publication label |
| --- | --- | --- |
| `sepsis` | `sepsis` | Sepsis |
| `etiology` | `etiology_endpoint` | GNB vs non-GNB |
| `resistance` | `infection_gate`, `resistance_endpoint`, `resistance_cascade` | Infection gate and cefalosporin resistance |

The infection gate belongs to the resistance module because it routes the
resistance endpoint. It is reported separately and immediately before the
resistance cascade in publication figures.

## Target roles

Raw column names are data-contract identifiers and must not be changed by
reporting code. Use `mepram.schema.canonical_target_role()` to map them to:

| Semantic role | Accepted raw columns |
| --- | --- |
| `sepsis` | `sepsis` |
| `infection_gate` | `infected_yes_no`, `infected_yes_no_wother_cultures` |
| `etiology_gnb_selected` | `resultado_hemo_gnbselected_binary`, `resultado_inf_gnbselected_binary` |
| `etiology_gnb_all` | `resultado_hemo_gnball_binary`, `resultado_inf_gnball_binary` |
| `resistance_cephalosporin` | `resistente_cefalosporina` |

Historical roles such as `gate`, `etiology_subtype`, and
`resistance_subtype` are accepted only at compatibility boundaries.

## Evaluation semantics

- `infection_gate`: gate component metrics on its own holdout.
- `etiology_endpoint`: direct or conditional etiology endpoint metrics,
  depending on the fitted artifact.
- `resistance_endpoint`: stage-2 metrics conditional on gate-positive rows.
- `resistance_cascade`: end-to-end gate-to-resistance metrics on the full
  endpoint cohort. This is the primary resistance comparison.

Conditional endpoint metrics and full-cascade metrics must never be merged or
labelled as the same evaluation. Their cohorts and denominators differ.

## Artifact layout

The canonical layout for new experiments is:

```text
experiment/
├── input.csv
├── config/
│   ├── benchmark.yml
│   └── selections.yml
├── manifest/
│   └── plan.json
├── runs/
│   ├── sepsis/
│   ├── etiology/
│   └── resistance/
│       ├── gate/
│       ├── endpoint/
│       └── cascade/
├── evaluation/
└── plots/
```

Current `01-sepsis`, `level1_*`, `stage1`, and `stage2` directories are legacy
paths. Readers must support them; migration should be explicit and checksum
verified rather than performed automatically.

## Publication requirements

Every publication comparison must record:

1. baseline and production names;
2. canonical scope and raw source scope;
3. target role and raw target column;
4. evaluation type (`component`, `conditional_subtype`, or `full_cascade`);
5. cohort row counts and cohort identity status;
6. metric definition and direction of delta;
7. data/config/model artifact hashes.

## Legacy package boundary

`bacthecom/` is a separate historical implementation. It is not imported by
the `mepram` workflows and its target names, folder layout and modelling
assumptions are not guaranteed to match this contract. It is retained for
provenance and must not be mixed into a MEPRAM publication run. New code
belongs under `mepram/`; reproductions using the legacy package must record
its commit and configuration separately.

Repository-wide unused-code claims are not made automatically: dynamic
imports, notebooks and Slurm entry points make reachability ambiguous. The
safe policy is to isolate and deprecate legacy modules first, then remove them
only after a release-specific dependency audit.

