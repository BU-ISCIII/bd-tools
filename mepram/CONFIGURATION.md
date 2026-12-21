# Configuration contract

`preprocess/config/ml_benchmark.yml` is the canonical configuration for new
MEPRAM benchmark and production experiments. It contains the current cohort,
identifier, leakage-control, split, missing-data and feature-view policy.

`ml_benchmark/configs/ml_benchmark_config.yml` is retained as a versioned
legacy snapshot for the earlier `analysis44` benchmark. It must not be used as
the source for a new publication result unless the resulting manifest records
that choice explicitly.

Both files now declare `schema_version: "1.0"` and the same semantic target
roles. Raw analytical column names are intentionally preserved because they
are part of the data contract; reports and manifests use the semantic names:

| Raw column | Semantic role |
| --- | --- |
| `sepsis` | `sepsis` |
| `infected_yes_no_wother_cultures` | `infection_gate` |
| `resultado_inf_gnbselected_binary` | `etiology_gnb_selected` |
| `resultado_inf_gnball_binary` | `etiology_gnb_all` |
| `resistente_cefalosporina` | `resistance_cephalosporin` |

Every completed experiment must retain the exact configuration file and its
SHA-256 digest in the manifest. Do not edit a configuration in place after a
run; create a new experiment directory and record the new configuration hash.
