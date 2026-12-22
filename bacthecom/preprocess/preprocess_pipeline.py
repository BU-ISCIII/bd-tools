from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sqlite3
import subprocess
import unicodedata

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

# Reuse source-neutral clinical rules for every ingestion path.
try:
    from preprocess_features import (
        HEPATOPATHY_SOURCE_COLUMNS,
        consciousness_flag,
        hepatopathy_features,
        resolve_polymicrobial_episodes,
        slug,
    )
except ImportError:  # pragma: no cover - package import path
    from .preprocess_features import (
        HEPATOPATHY_SOURCE_COLUMNS,
        consciousness_flag,
        hepatopathy_features,
        resolve_polymicrobial_episodes,
        slug,
    )


ROOT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ROOT_DIR.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "playground" / "db_bacthecom.db"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "playground" / "preprocess_bacthecom_mortality.csv"
DEFAULT_CONFIG_PATH = ROOT_DIR / "config" / "preprocess_bacthecom.yml"

# Final ML row definition: one row per patient admission and the selected blood-culture date.
# The selected blood culture is the earliest fecha_hemocultivo on/after admission,
# allowing a 2-day pre-admission buffer.
BASE_ADMISSION_KEYS = ["record_id", "fecha_ingreso"]
EPISODE_KEYS = ["record_id", "fecha_ingreso", "fecha_hemocultivo"]
ADMISSION_KEYS = EPISODE_KEYS
HEMOCULTURE_PRE_ADMISSION_BUFFER_DAYS = 2


@dataclass
class VariableChange:
    kind: str
    source: str | list[str]
    target: str | list[str]
    how: str
    variable_type: str = ""
    n_classes: int | dict[str, int] | None = None
    descriptions: dict[str, str] = field(default_factory=dict)


@dataclass
class TableLog:
    table_name: str
    input_rows: int
    output_rows: int
    input_columns: list[str]
    output_columns: list[str]
    merge_keys: list[str]
    columns_lost: list[str] = field(default_factory=list)
    columns_dropped_count: int = 0
    created_variables: list[VariableChange] = field(default_factory=list)
    recoded_variables: list[VariableChange] = field(default_factory=list)
    transformed_variables: list[VariableChange] = field(default_factory=list)
    dropped_variables: list[VariableChange] = field(default_factory=list)
    role_variables: list[VariableChange] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    validation_checks: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class PreprocessResult:
    df: pd.DataFrame
    log: TableLog


@dataclass
class PipelineArtifacts:
    tables: dict[str, pd.DataFrame]
    logs: list[TableLog]


def normalize_text(value: Any) -> str:
    if pd.isna(value):
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    for token in ["/", "+", "(", ")", ",", "-", "_"]:
        text = text.replace(token, " ")
    return " ".join(text.lower().strip().split())


def microbiology_options(config: dict[str, Any]) -> dict[str, Any]:
    """Read microbiology settings from the canonical merged_csv config block."""
    return config.get("microbiology") or config.get("merged_csv", {}).get("microbiology", {})


def merged_csv_options(config: dict[str, Any]) -> dict[str, Any]:
    return config.get("merged_csv", {}) or {}


def _numeric_feature(frame: pd.DataFrame, column: str) -> pd.Series:
    if column not in frame.columns:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    values = frame[column]
    if isinstance(values, pd.DataFrame):
        values = values.iloc[:, 0]
    return pd.to_numeric(values, errors="coerce")


def add_inflammatory_indices(frame: pd.DataFrame) -> pd.DataFrame:
    """Add NLR, PLR and SII while preserving missingness."""
    result = frame.copy()
    neutrophils = _numeric_feature(result, "neutrofilos")
    lymphocytes = _numeric_feature(result, "linfocitos")
    platelets = _numeric_feature(result, "plaquetas")
    valid = lymphocytes.gt(0) & neutrophils.ge(0) & platelets.ge(0)
    result["NLR"] = (neutrophils / lymphocytes).where(valid)
    result["PLR"] = (platelets / lymphocytes).where(valid)
    # BACTHECOM CBC values are conventionally supplied as cells/uL;
    # calculate SII in 10^9/L units.
    result["SII"] = (
        (platelets / 1000.0) * (neutrophils / 1000.0) / (lymphocytes / 1000.0)
    ).where(valid)
    return result


def add_gram_infection_flags(
    frame: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    """Recode current hemoculture organisms using YAML-configured vocabularies."""
    result = frame.copy()
    microbiology = microbiology_options(config)
    negative_tokens = tuple(
        normalize_text(value)
        for value in microbiology.get("gram_negative_microorganisms", [])
    )
    non_negative_tokens = tuple(
        normalize_text(value)
        for value in microbiology.get("non_gnb_microorganisms", [])
    )
    values = pd.Series("", index=result.index, dtype="string")
    observed = pd.Series(False, index=result.index)
    for column in ("microorganismo", "microorganismo_recoded", "organism_list"):
        if column not in result.columns:
            continue
        current = result[column].astype("string").fillna("").str.strip()
        values = values + " " + current.map(normalize_text)
        observed |= current.ne("")
    gram_negative = values.map(lambda value: any(token in value for token in negative_tokens))
    non_gnb = values.map(lambda value: any(token in value for token in non_negative_tokens))
    known = observed & (gram_negative | non_gnb)
    result["GNB_infection"] = gram_negative.astype(float).where(known)
    result["nonGNB_infection"] = non_gnb.astype(float).where(known)
    return result


def add_derived_features(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Apply shared laboratory and hemoculture-derived predictors."""
    return add_gram_infection_flags(add_inflammatory_indices(frame), config)


def classify_microorganism(value: Any) -> str:
    """Classify raw microorganism names into the BactHeCom modelling groups.

    This mirrors the original exploratory preprocessing but keeps it local to this
    script so the pipeline does not depend on notebook-only utils.py.
    """
    text = normalize_text(value)
    if not text:
        return "Other"
    if "escherichia coli" in text or text.startswith("e coli"):
        return "E_coli"
    if "klebsiella pneumoniae" in text or text.startswith("k pneumoniae"):
        return "K_pneumoniae"
    if "pseudomonas aeruginosa" in text or text.startswith("p aeruginosa"):
        return "P_aeruginosa"
    if "staphylococcus aureus" in text or text.startswith("s aureus"):
        return "S_aureus"
    if "enterococcus" in text:
        return "Enterococcus"
    enterobacterales_tokens = [
        "enterobacter", "serratia", "proteus", "citrobacter", "morganella",
        "providencia", "raoultella", "hafnia", "kluyvera", "salmonella",
        "shigella", "yersinia", "klebsiella", "escherichia",
    ]
    if any(token in text for token in enterobacterales_tokens):
        return "Enterobacterias"
    return "Other"


def microorganism_species_label(value: Any) -> str:
    """Return first two tokens joined by underscore, as in the original notebook."""
    text = str(value).strip() if not pd.isna(value) else ""
    if not text:
        return ""
    return "_".join(text.split()[:2])


def add_change(
    log: TableLog,
    section: str,
    *,
    source: str | list[str],
    target: str | list[str],
    how: str,
    variable_type: str = "",
    n_classes: int | dict[str, int] | None = None,
    descriptions: dict[str, str] | None = None,
) -> None:
    getattr(log, section).append(
        VariableChange(
            kind=section,
            source=source,
            target=target,
            how=how,
            variable_type=variable_type,
            n_classes=n_classes,
            descriptions=descriptions or {},
        )
    )


def finalize_log(
    *,
    table_name: str,
    input_df: pd.DataFrame,
    output_df: pd.DataFrame,
    merge_keys: Iterable[str],
) -> TableLog:
    return TableLog(
        table_name=table_name,
        input_rows=len(input_df),
        output_rows=len(output_df),
        input_columns=input_df.columns.tolist(),
        output_columns=output_df.columns.tolist(),
        merge_keys=list(merge_keys),
        columns_lost=sorted(set(input_df.columns) - set(output_df.columns)),
    )


def git_output(args: list[str]) -> str:
    try:
        completed = subprocess.run(
            ["git", *args],
            cwd=ROOT_DIR.parent.parent,
            check=True,
            capture_output=True,
            text=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return ""
    return completed.stdout.strip()


def run_metadata(run_label: str) -> dict[str, str]:
    tracked = [
        "bacthecom/preprocess/preprocess_pipeline.py",
        "bacthecom/preprocess/preprocess_features.py",
        "bacthecom/preprocess/preprocess_merged_csv.py",
        "bacthecom/preprocess/merging_cohort.py",
        "bacthecom/preprocess/preprocess_report.py",
        "bacthecom/preprocess/build_summary_excel_file.py",
        "bacthecom/preprocess/config/merging_cohort.yml",
        "bacthecom/preprocess/config/preprocess_bacthecom.yml",
        "bacthecom/preprocess/config/preprocess_bacthecom_report.yml",
    ]
    dirty = git_output(["status", "--porcelain", "--", *tracked])
    return {
        "config_name": "bacthecom_mortality_episode_level",
        "config_version": "0.1.0",
        "config_path": "",
        "git_head_commit": git_output(["rev-parse", "HEAD"]),
        "preprocess_script_commit": git_output(
            ["log", "-1", "--format=%H", "--", "bacthecom/preprocess/preprocess_pipeline.py"]
        ),
        "preprocess_script_blob": git_output(["hash-object", "bacthecom/preprocess/preprocess_pipeline.py"]),
        "preprocess_code_dirty": "yes" if dirty else "no",
        "run_label": run_label,
    }


def deep_update(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = value
    return result


def default_config() -> dict[str, Any]:
    return {
        "metadata": {
            "config_name": "bacthecom_mortality_episode_level",
            "config_version": "0.2.0",
        },
        "episode_definition": {
            "base_admission_keys": BASE_ADMISSION_KEYS,
            "episode_keys": ADMISSION_KEYS,
            "hemoculture_pre_admission_buffer_days": HEMOCULTURE_PRE_ADMISSION_BUFFER_DAYS,
        },
        "stratify_admission": {
            "enabled": False,
            "column": "area_hosp",
            "categories": {
                "uci": ["uci"],
                "urgencias": ["urgencias"],
                "general": ["general"],
            },
        },
        "targets": {
            "early_mortality": {
                "windows_days": [7, 14, 30],
                # Benchmark early mortality is computed from admission date.
                # Hemoculture-based early mortality columns are intentionally not created.
                "columns": {
                "admission_7": "mortalidad_7_dias",
                "admission_14": "mortalidad_14_dias",
                    "admission_30": "mortalidad_30_dias",
                },
            },
            "required_final_targets": [
                "mortalidad_7_dias",
                "mortalidad_14_dias",
                "mortalidad_30_dias",
            ],
        },
        "features": {
            "use_tto_empirico": False,
            "laboratory": {
                "transform": "log1p_selected",
                "log1p_columns": [],
                "skip_log1p_columns": [],
                "negative_values_to_nan": True,
            },
            "vital_signs": {
                "oxygen_saturation_scale": "auto",
                "oxygen_saturation_threshold_fraction": 0.90,
                "oxygen_saturation_threshold_percent": 90,
            },
        },
        "filtering": {
            "always_keep_columns": [
                "record_id",
                "fecha_ingreso",
                "fecha_hemocultivo",
                "mortalidad_14_dias",
                "mortalidad_30_dias",
            ],
            "drop_columns": [
                "index",
                "episode_key",
                "fecha_nacimiento",
                "age_at_admission",
                "age_at_hemoculture",
                "tto_empirico_antimicrobiano",
                "tipo_cancer",
                "tipo_hepatopatia",
                "causa_inmunosupresion",
                "clasificacion_quemadura",
                "duracion_sintoma",
                "prolonged_symptoms",
                "laboratorio_n_rows",
                "fecha_alta",
                "fecha_mortalidad",
                "mortalidad_any",
                "mortalidad_sqlite",
                "foco_fiebre_sin_foco",
                "prev_hospit_30d",
                "dias_hemocultivo_mortalidad",
                "duracion_UCI",
                "dias_hemocultivo_ingresoUCI",
                "dias_hemocultivo_salidaUCI",
                "fecha_ingreso_UCI",
                "uci_por_el_episodio",
                "episode_id",
                "id_cultivo",
                "especimen",
                "organism_list",
                "resistance_mechanism_labels",
                "microorganismo_recoded",
                "dominant_microorganism",
                "fenotipo_resistencia",
                "resistance_mechanism_target",
                "resistente_cefalosporina",
            ],
            "drop_patterns": [
                "*_mean",
                "*_max",
                "treatment_*",
                "antibiogram_*",
                "infection_*_count",
            ],
            "forbidden_predictor_columns": [
                "fecha_alta",
                "fecha_mortalidad",
                "dias_hemocultivo_mortalidad",
                "duracion_UCI",
                "dias_hemocultivo_ingresoUCI",
                "dias_hemocultivo_salidaUCI",
                "fecha_ingreso_UCI",
                "uci_por_el_episodio",
                "mortalidad",
            ],
        },
        "validation": {
            "require_unique_episode_keys": True,
            "validate_binary_targets": True,
            "log_target_prevalence": True,
        },
    }


def load_config(config_path: Path) -> dict[str, Any]:
    config = default_config()
    if config_path.exists():
        if yaml is None:
            raise ImportError(
                "PyYAML is required to read preprocess_bacthecom.yml. "
                "Install it with: pip install pyyaml"
            )
        with config_path.open("r", encoding="utf-8") as handle:
            user_config = yaml.safe_load(handle) or {}
        if not isinstance(user_config, dict):
            raise ValueError(f"Config file must contain a YAML mapping: {config_path}")
        config = deep_update(config, user_config)
    return config


def config_drop_columns(config: dict[str, Any], columns: list[str]) -> list[str]:
    filtering = config.get("filtering", {})
    always_keep = set(filtering.get("always_keep_columns", []))
    selected: list[str] = []

    for entry in filtering.get("drop_columns", []):
        if entry in columns and entry not in always_keep:
            selected.append(entry)

    for pattern in filtering.get("drop_patterns", []):
        matches = sorted(fnmatch.filter(columns, pattern))
        selected.extend(column for column in matches if column not in always_keep)

    return list(dict.fromkeys(selected))


def validate_binary_target_column(df: pd.DataFrame, target: str) -> None:
    if target not in df.columns:
        raise ValueError(f"Required target column is missing from final dataset: {target}")
    values = set(pd.Series(df[target]).dropna().unique().tolist())
    if not values.issubset({0, 1, 0.0, 1.0, True, False}):
        raise ValueError(f"Target {target} is not binary. Observed values: {sorted(map(str, values))}")


def append_target_validation_checks(log: TableLog, df: pd.DataFrame, config: dict[str, Any]) -> None:
    required_targets = config.get("targets", {}).get("required_final_targets", [])
    validate_binary = config.get("validation", {}).get("validate_binary_targets", True)
    log_prevalence = config.get("validation", {}).get("log_target_prevalence", True)

    for target in required_targets:
        if validate_binary and target.startswith("mortalidad"):
            validate_binary_target_column(df, target)
        if target in df.columns and log_prevalence:
            positive = pd.to_numeric(df[target], errors="coerce")
            log.validation_checks.append(f"{target}_n:{int(positive.notna().sum())}")
            log.validation_checks.append(f"{target}_positive:{int(positive.fillna(0).sum())}")
            log.validation_checks.append(f"{target}_positive_rate:{positive.mean():.6f}")


def create_mortality_targets(df: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    result = df.drop(columns=df.filter(regex=r"^mortalidad_(?:(?:7|14|30)_)?dias_desde_.+$").columns).copy()

    if "fecha_mortalidad" in result.columns:
        result["fecha_mortalidad"] = pd.to_datetime(result["fecha_mortalidad"], errors="coerce")

    # Preserve the all-cause SQLite flag for records without a death date.
    if "mortalidad" in result.columns and "mortalidad_sqlite" not in result.columns:
        result["mortalidad_sqlite"] = pd.to_numeric(result["mortalidad"], errors="coerce")
    result = result.drop(columns=["mortalidad_30_dias_sqlite", "mortalidad_30_dias_sqlite_mismatch"], errors="ignore")

    # Prefer the explicit death date for benchmark target creation. If the death
    # date is unavailable, fall back only for all-cause mortality from SQLite.
    if "fecha_mortalidad" in result.columns:
        result["mortalidad_any"] = result["fecha_mortalidad"].notna().astype(int)
        if "mortalidad_sqlite" in result.columns:
            result["mortalidad_any"] = np.where(
                result["mortalidad_any"].eq(1) | result["mortalidad_sqlite"].eq(1),
                1,
                0,
            )
    elif "mortalidad_sqlite" in result.columns:
        result["mortalidad_any"] = result["mortalidad_sqlite"].fillna(0).astype(int)
    else:
        return result

    target_config = config.get("targets", {}).get("early_mortality", {})
    windows = target_config.get("windows_days", [7, 14, 30])
    columns = target_config.get("columns", {})

    def in_window(reference_col: str, days: int) -> pd.Series:
        if reference_col not in result.columns or "fecha_mortalidad" not in result.columns:
            return pd.Series(0, index=result.index, dtype=int)
        reference = pd.to_datetime(result[reference_col], errors="coerce")
        delta = result["fecha_mortalidad"] - reference
        return (
            result["fecha_mortalidad"].notna()
            & reference.notna()
            & (delta >= pd.Timedelta(days=0))
            & (delta <= pd.Timedelta(days=int(days)))
        ).astype(int)

    # Benchmark labels: recompute from admission date and overwrite any same-name
    # SQLite columns. Only admission-referenced early mortality is generated.
    if 7 in windows:
        result[columns.get("admission_7", "mortalidad_7_dias")] = in_window("fecha_ingreso", 7)
    if 14 in windows:
        result[columns.get("admission_14", "mortalidad_14_dias")] = in_window("fecha_ingreso", 14)
    if 30 in windows:
        result[columns.get("admission_30", "mortalidad_30_dias")] = in_window("fecha_ingreso", 30)

    return result


def create_hospitalization_duration_flags(df: pd.DataFrame) -> pd.DataFrame:
    """Create cumulative prolonged-stay indicators from the supplied duration."""
    result = df.copy()
    if "duracion_hospitalizacion" not in result.columns:
        return result
    duration = pd.to_numeric(result["duracion_hospitalizacion"], errors="coerce")
    for days, name in (
        (7, "estancia_prolongada_7d"),
        (14, "estancia_prolongada_14d"),
        (30, "estancia_prolongada_30d"),
    ):
        result[name] = duration.ge(days).where(duration.notna(), pd.NA).astype("Int64")
    return result


def nullify_configured_admission_area_indicators(
    frame: pd.DataFrame, config: dict[str, Any]
) -> pd.DataFrame:
    """Set configured admission-area indicators to missing for selected hospitals."""
    options = config.get("stratify_admission", {}).get("null_indicators_by_hospital", {}) or {}
    hospitals = {
        str(value).strip().casefold()
        for value in options.get("hospitals", [])
        if str(value).strip()
    }
    columns = [str(column) for column in options.get("columns", [])]
    if not hospitals or not columns:
        return frame

    hospital_column = next(
        (column for column in ("centro", "hospital", "hospital_cohort") if column in frame.columns),
        None,
    )
    if hospital_column is None:
        return frame

    selected = frame[hospital_column].astype("string").str.strip().str.casefold().isin(hospitals)
    for column in columns:
        if column in frame.columns:
            frame.loc[selected, column] = np.nan
    return frame



def choose_lab_transform_columns(lab_columns: list[str], config: dict[str, Any]) -> tuple[set[str], set[str]]:
    lab_config = config.get("features", {}).get("laboratory", {})
    transform = lab_config.get("transform", "log1p_selected")
    explicit_log = set(lab_config.get("log1p_columns", []) or [])
    explicit_skip = set(lab_config.get("skip_log1p_columns", []) or [])

    if transform == "none":
        return set(), explicit_skip
    if transform == "log1p_all":
        return set(lab_columns) - explicit_skip, explicit_skip
    if transform == "log1p_selected":
        return explicit_log & set(lab_columns), explicit_skip
    raise ValueError(f"Unsupported laboratory transform: {transform}")


def load_laboratory_reference_ranges(config: dict[str, Any]) -> list[dict[str, Any]]:
    """Load the compact hospital/date/feature reference-interval table."""
    if "_laboratory_reference_ranges" in config:
        return config["_laboratory_reference_ranges"]
    path_value = config.get("features", {}).get("laboratory", {}).get("reference_intervals_path")
    if not path_value or yaml is None:
        return []
    configured = Path(str(path_value))
    candidates = [configured]
    if not configured.is_absolute():
        candidates.extend([
            Path.cwd() / configured,
            ROOT_DIR.parents[3] / configured,
        ])
    path = next((candidate for candidate in candidates if candidate.exists()), None)
    if path is None:
        raise FileNotFoundError(f"Laboratory reference intervals not found: {path_value}")
    with path.open("r", encoding="utf-8") as handle:
        payload = yaml.safe_load(handle) or {}
    ranges = payload.get("ranges", [])
    if isinstance(ranges, dict):
        # Compact representation: hospital -> feature -> interval rows.
        # Proxies are expanded here so the rest of the pipeline uses one
        # simple hospital/date/feature lookup structure.
        proxies = payload.get("proxies", {}) or {}
        expanded: list[dict[str, Any]] = []

        def add_hospital(hospital: str, feature_map: dict[str, Any]) -> None:
            for feature, entries in feature_map.items():
                if not isinstance(entries, list):
                    continue
                for entry in entries:
                    if not isinstance(entry, dict):
                        continue
                    periods = entry.get("periods") or [entry.get("period", entry.get("year_month"))]
                    for period in periods:
                        expanded.append({
                            "hospital": hospital,
                            "feature": feature,
                            "year_month": period,
                            "limits": entry.get("limits"),
                            "sex": entry.get("sex", "both"),
                            "age": entry.get("age"),
                        })

        for hospital, feature_map in ranges.items():
            if hospital in proxies:
                continue
            add_hospital(hospital, feature_map)
        for hospital, proxy in proxies.items():
            # The compact YAML accepts either the legacy shorthand
            # ``RS: HURYC`` or the auditable form
            # ``RS: {hospital: HURYC, reason: ...}``.
            source_hospital = (
                proxy.get("hospital") if isinstance(proxy, dict) else proxy
            )
            if source_hospital in ranges:
                add_hospital(hospital, ranges[source_hospital])
        ranges = expanded
    if not isinstance(ranges, list):
        raise ValueError(f"Laboratory reference intervals must contain a 'ranges' list or mapping: {path}")
    config["_laboratory_reference_ranges"] = [entry for entry in ranges if isinstance(entry, dict)]
    return config["_laboratory_reference_ranges"]


def laboratory_reference_thresholds(
    frame: pd.DataFrame,
    source: str,
    config: dict[str, Any],
    side: str,
) -> tuple[pd.Series, pd.Series]:
    """Return row-specific limits and whether a reference interval matched."""
    ranges = load_laboratory_reference_ranges(config)
    nan = pd.Series(np.nan, index=frame.index, dtype=float)
    matched = pd.Series(False, index=frame.index, dtype=bool)
    if not ranges:
        return nan, matched

    aliases = {
        "huvr": "HUVR",
        "hurs": "RS",
        "rs": "RS",
        "huryc": "HURYC",
        "ryc": "HURYC",
        "huvh": "HUVH",
        "husc": "HUSC",
    }
    hospitals = frame.get("centro", pd.Series("", index=frame.index)).astype("string").str.strip().str.casefold()
    hospitals = hospitals.map(lambda value: "" if pd.isna(value) else aliases.get(value, value.upper()))
    dates = pd.to_datetime(frame.get("fecha_ingreso", pd.Series(pd.NaT, index=frame.index)), errors="coerce")
    sex_numeric = frame.get("__sexo_for_anemia", pd.Series(np.nan, index=frame.index))
    sexes = sex_numeric.map({0: "female", 1: "male"})
    ages = pd.to_numeric(frame.get("__age_for_laboratory", pd.Series(np.nan, index=frame.index)), errors="coerce")
    target = pd.Series(np.nan, index=frame.index, dtype=float)

    usable = [r for r in ranges if r.get("hospital") and r.get("feature") == source]
    for idx in frame.index:
        hospital = hospitals.loc[idx]
        date = dates.loc[idx]
        if not hospital or pd.isna(date):
            continue
        age = ages.loc[idx]
        sex = sexes.loc[idx]
        candidates = []
        for entry in usable:
            if str(entry.get("hospital")).casefold() != str(hospital).casefold():
                continue
            period = entry.get("year_month") or []
            if len(period) != 2 or date < pd.Timestamp(period[0]) or date > pd.Timestamp(period[1]):
                continue
            entry_sex = str(entry.get("sex", "both")).casefold()
            if entry_sex not in {"both", "female", "male"}:
                continue
            if entry_sex != "both" and (pd.isna(sex) or entry_sex != sex):
                continue
            age_range = entry.get("age")
            if age_range is not None:
                if pd.isna(age) or len(age_range) != 2:
                    continue
                lower_age, upper_age = age_range
                if lower_age is not None and age < float(lower_age):
                    continue
                if upper_age is not None and age > float(upper_age):
                    continue
            limits = entry.get("limits") or [None, None]
            if len(limits) != 2:
                continue
            if age_range is not None:
                lower_age = float(age_range[0]) if age_range[0] is not None else -999.0
                upper_age = float(age_range[1]) if age_range[1] is not None else 999.0
                age_width = upper_age - lower_age
            else:
                age_width = 1_000_000.0
            specificity = (entry_sex != "both", age_range is not None, -age_width)
            candidates.append((specificity, limits))
        if not candidates:
            continue
        limits = sorted(candidates, key=lambda item: item[0], reverse=True)[0][1]
        threshold = pd.to_numeric(
            limits[0 if side == "lower" else 1], errors="coerce"
        )
        # YAML retains source units. Convert only the selected threshold to
        # the current laboratory-frame scale; the source values in YAML are
        # never rewritten. Hospital overrides take precedence over defaults.
        scale_config = config.get("features", {}).get("laboratory", {}).get(
            "reference_interval_scales", {}
        ) or {}
        scale = (scale_config.get("default", {}) or {}).get(source, 1)
        hospital_scales = (scale_config.get("hospitals", {}) or {}).get(hospital, {}) or {}
        scale = hospital_scales.get(source, scale)
        threshold *= float(scale)
        target.loc[idx] = threshold
        matched.loc[idx] = True
    return target, matched


def create_laboratory_binary_features(
    frame: pd.DataFrame,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Create configured clinical flags from untransformed laboratory values."""
    rules = config.get("features", {}).get("laboratory", {}).get("binary_features", []) or []
    result = frame.copy()
    descriptions: dict[str, dict[str, Any]] = {}
    for rule in rules:
        source = str(rule["original"])
        target = str(rule["new_feature"])
        values = _numeric_feature(result, source)
        condition = str(rule.get("condition", "lt")).lower()
        use_reference = bool(
            rule.get(
                "use_reference_interval",
                config.get("features", {}).get("laboratory", {}).get("use_reference_intervals", False),
            )
        )
        reference_side = "lower" if condition in {"lt", "le", "sex_lt", "sex_le"} else "upper"
        reference_threshold, reference_matched = laboratory_reference_thresholds(
            result, source, config, reference_side
        ) if use_reference else (
            pd.Series(np.nan, index=result.index, dtype=float),
            pd.Series(False, index=result.index, dtype=bool),
        )
        # Map each row independently so pooled and hospital-scoped runs use
        # the same interval lookup. There is deliberately no configured
        # numerical fallback: an unavailable interval yields a missing flag.
        if condition.startswith("sex_"):
            sex_condition = condition.removeprefix("sex_")
            if sex_condition not in {"lt", "le", "gt", "ge"}:
                raise ValueError(f"Unsupported sex-specific laboratory condition: {condition}")
            threshold = pd.Series(np.nan, index=result.index, dtype=float)
            threshold = threshold.mask(reference_matched, reference_threshold)
            sex_comparisons = {
                "lt": values.lt(threshold), "le": values.le(threshold),
                "gt": values.gt(threshold), "ge": values.ge(threshold),
            }
            flag = sex_comparisons[sex_condition].where(threshold.notna(), np.nan)
        else:
            threshold = reference_threshold
            comparisons = {
                "lt": values.lt(threshold), "le": values.le(threshold),
                "gt": values.gt(threshold), "ge": values.ge(threshold),
            }
            if condition not in comparisons:
                raise ValueError(f"Unsupported laboratory binary condition: {condition}")
            flag = comparisons[condition].where(threshold.notna(), np.nan)
        result[target] = flag.where(values.notna(), np.nan).astype(float)
        descriptions[target] = {
            "original": source, "condition": condition,
            "threshold_source": "reference_interval" if use_reference else "configured",
            "reference_interval": use_reference,
            "priority": rule.get("priority"),
        }
    return result, descriptions


def oxygen_saturation_threshold(values: pd.Series, config: dict[str, Any]) -> float:
    vital_config = config.get("features", {}).get("vital_signs", {})
    scale = vital_config.get("oxygen_saturation_scale", "auto")
    if scale == "fraction":
        return float(vital_config.get("oxygen_saturation_threshold_fraction", 0.90))
    if scale == "percent":
        return float(vital_config.get("oxygen_saturation_threshold_percent", 90))
    if scale != "auto":
        raise ValueError(f"Unsupported oxygen_saturation_scale: {scale}")

    observed = pd.to_numeric(values, errors="coerce").dropna()
    if observed.empty:
        return float(vital_config.get("oxygen_saturation_threshold_fraction", 0.90))
    return (
        float(vital_config.get("oxygen_saturation_threshold_percent", 90))
        if observed.median() > 1
        else float(vital_config.get("oxygen_saturation_threshold_fraction", 0.90))
    )


def hemoculture_buffer_days(config: dict[str, Any]) -> int:
    return int(
        config.get("episode_definition", {}).get(
            "hemoculture_pre_admission_buffer_days",
            HEMOCULTURE_PRE_ADMISSION_BUFFER_DAYS,
        )
    )


def attach_metadata(log: TableLog, metadata: dict[str, str]) -> None:
    log.metadata.update(metadata)


def export_logs(
    logs: list[TableLog],
    *,
    summary_output_path: Path,
    detailed_output_path: Path,
) -> pd.DataFrame:
    summary_records: list[dict[str, Any]] = []
    detailed_records: list[dict[str, Any]] = []
    for log in logs:
        columns_lost = sorted(set(log.input_columns) - set(log.output_columns))
        dropped_sources = [change.source for change in log.dropped_variables]
        dropped_count = sum(
            len(source) if isinstance(source, list) else 1 for source in dropped_sources
        )
        summary_records.append(
            {
                "table_name": log.table_name,
                "input_rows": log.input_rows,
                "output_rows": log.output_rows,
                "input_column_count": len(log.input_columns),
                "output_column_count": len(log.output_columns),
                "columns_dropped_count": dropped_count,
                "columns_dropped": "; ".join(
                    ", ".join(source) if isinstance(source, list) else str(source)
                    for source in dropped_sources
                ),
                "columns_lost_count": len(columns_lost),
                "columns_lost": "; ".join(columns_lost),
                "merge_keys": ",".join(log.merge_keys),
                "warning_count": len(log.warnings),
                "note_count": len(log.notes),
                "validation_count": len(log.validation_checks),
                "config_name": log.metadata.get("config_name", ""),
                "config_version": log.metadata.get("config_version", ""),
                "git_head_commit": log.metadata.get("git_head_commit", ""),
                "preprocess_script_commit": log.metadata.get("preprocess_script_commit", ""),
                "preprocess_script_blob": log.metadata.get("preprocess_script_blob", ""),
                "preprocess_code_dirty": log.metadata.get("preprocess_code_dirty", ""),
                "run_label": log.metadata.get("run_label", ""),
            }
        )
        detail = asdict(log)
        detail.update(
            {
                "input_column_number": len(log.input_columns),
                "output_column_number": len(log.output_columns),
                "columns_dropped_count": dropped_count,
                "columns_dropped": dropped_sources,
                "columns_lost_count": len(columns_lost),
                "columns_lost": columns_lost,
            }
        )
        detailed_records.append(detail)
    summary = pd.DataFrame.from_records(summary_records)
    summary.to_csv(summary_output_path, index=False)
    detailed_output_path.write_text(
        json.dumps(detailed_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return summary


def load_tables(db_path: Path) -> dict[str, pd.DataFrame]:
    with sqlite3.connect(db_path) as conn:
        table_names = pd.read_sql_query(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'",
            conn,
        )["name"].tolist()
        return {name: pd.read_sql_query(f'SELECT * FROM "{name}"', conn) for name in table_names}


def restore_huvh_charlson_from_workbook(
    tables: dict[str, pd.DataFrame], config: dict[str, Any]
) -> dict[str, Any]:
    """Restore HUVH Charlson values missing from the v4 SQLite export.

    SQLite and the workbook use different patient identifiers, so this joins at
    episode level. Conflicting workbook values are left missing rather than
    guessed.
    """
    options = config.get("excel_fallbacks", {}).get("huvh_charlson", {})
    if not options.get("enabled", False):
        return {"enabled": False, "matched_rows": 0, "ambiguous_rows": 0}
    source_path = Path(str(options["source_file"]))
    if not source_path.exists():
        raise FileNotFoundError(f"HUVH Charlson source workbook not found: {source_path}")
    admission = tables.get("episodio_ingreso")
    symptoms = tables.get("signos_sintomas")
    if admission is None or symptoms is None or "indice_de_charlson" not in symptoms.columns:
        return {"enabled": True, "matched_rows": 0, "ambiguous_rows": 0,
                "status": "required_table_or_column_missing"}

    source = pd.read_excel(
        source_path, sheet_name=options.get("sheet", "Hoja1"),
        usecols=["fecha_ingreso", "fecha_hemocultivo", "fecha_alta", "indice_de_charlson"],
        engine="openpyxl",
    )
    date_columns = ["fecha_ingreso", "fecha_hemocultivo", "fecha_alta"]
    for column in date_columns:
        source[column] = pd.to_datetime(source[column], errors="coerce").dt.normalize()
    source["indice_de_charlson"] = pd.to_numeric(source["indice_de_charlson"], errors="coerce")
    source = source.dropna(subset=date_columns)
    grouped = source.groupby(date_columns, dropna=False)["indice_de_charlson"]
    value_counts = grouped.nunique(dropna=True)
    ambiguous_keys = value_counts[value_counts > 1].index
    lookup = grouped.first()
    if len(ambiguous_keys):
        lookup = lookup.drop(index=pd.MultiIndex.from_tuples(ambiguous_keys, names=date_columns), errors="ignore")

    admission_dates = admission[["record_id", *date_columns]].copy()
    for column in date_columns:
        admission_dates[column] = pd.to_datetime(admission_dates[column], errors="coerce").dt.normalize()
    admission_dates = admission_dates.drop_duplicates(["record_id", "fecha_ingreso", "fecha_hemocultivo"])
    target = symptoms.copy()
    for column in ["fecha_ingreso", "fecha_hemocultivo"]:
        target[column] = pd.to_datetime(target[column], errors="coerce").dt.normalize()
    target = target.merge(
        admission_dates, on=["record_id", "fecha_ingreso", "fecha_hemocultivo"],
        how="left", validate="many_to_one", suffixes=("", "_admission"),
    )
    target["__charlson_source"] = pd.MultiIndex.from_frame(target[date_columns]).map(lookup)
    huvh = target["centro"].astype("string").str.strip().str.casefold().eq("huvh")
    fill = huvh & target["indice_de_charlson"].isna() & target["__charlson_source"].notna()
    target.loc[fill, "indice_de_charlson"] = target.loc[fill, "__charlson_source"]
    tables["signos_sintomas"] = target.drop(columns=["fecha_alta", "__charlson_source"])
    return {
        "enabled": True,
        "source_file": str(source_path),
        "source_rows": int(len(source)),
        "matched_rows": int(fill.sum()),
        "ambiguous_episode_keys": int(len(ambiguous_keys)),
        "ambiguous_rows": int((huvh & target["indice_de_charlson"].isna()).sum()),
    }


def filter_tables_by_hospital_selection(
    tables: dict[str, pd.DataFrame], hospital: str
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Keep one hospital from an integrated SQLite database.

    ``episodio_ingreso`` is the source of truth for the hospital label.  Other
    tables are restricted by its record ids so that tables without a ``centro``
    column remain aligned with the selected hospital.
    """
    requested = str(hospital).strip().casefold()
    source = tables.get("episodio_ingreso")
    if source is None:
        raise ValueError("SQLite hospital selection requires episodio_ingreso")
    hospital_column = next(
        (candidate for candidate in ("centro", "hospital", "hospital_cohort") if candidate in source.columns),
        None,
    )
    if hospital_column is None:
        raise ValueError("SQLite hospital selection requires a hospital column in episodio_ingreso")

    # Launcher scopes use short labels while the integrated SQLite database
    # stores the full centre names.
    aliases = {
        "vr": {"vr", "huvr"},
        "rs": {"rs", "hurs"},
        "ryc": {"ryc", "huryc"},
        "vh": {"vh", "huvh"},
        "sc": {"sc", "husc"},
    }
    wanted_values = aliases.get(requested, {requested})
    source_values = source[hospital_column].astype("string").str.strip().str.casefold()
    selected_source = source.loc[source_values.isin(wanted_values)].copy()
    if selected_source.empty:
        available = sorted(source_values.dropna().unique().tolist())
        raise ValueError(
            f"Hospital scope {hospital!r} matched no rows in {hospital_column}; "
            f"available values: {available}"
        )

    record_ids = set(selected_source["record_id"].dropna().astype(str)) if "record_id" in selected_source else set()
    filtered: dict[str, pd.DataFrame] = {}
    rows_by_table: dict[str, int] = {}
    for name, frame in tables.items():
        rows_by_table[name] = int(len(frame))
        if name == "episodio_ingreso":
            filtered[name] = selected_source
            continue
        if "record_id" in frame.columns and record_ids:
            mask = frame["record_id"].astype("string").isin(record_ids)
            if hospital_column in frame.columns:
                values = frame[hospital_column].astype("string").str.strip().str.casefold()
                mask &= values.isin(wanted_values)
            filtered[name] = frame.loc[mask].copy()
        elif hospital_column in frame.columns:
            values = frame[hospital_column].astype("string").str.strip().str.casefold()
            filtered[name] = frame.loc[values.isin(wanted_values)].copy()
        else:
            filtered[name] = frame

    return filtered, {
        "requested_scope": requested,
        "hospital_column": hospital_column,
        "matched_values": sorted(wanted_values),
        "selected_admission_rows": int(len(selected_source)),
        "source_rows_by_table": rows_by_table,
        "policy": "Integrated SQLite hospital scope selected from episodio_ingreso and propagated by record_id to all related tables.",
    }


def filter_tables_by_hospital(
    tables: dict[str, pd.DataFrame], config: dict[str, Any]
) -> tuple[dict[str, pd.DataFrame], dict[str, Any]]:
    """Apply configured hospital exclusions before any table processing."""
    options = config.get("hospital_filter", {}) or {}
    excluded_values = {
        str(value).strip().casefold()
        for value in options.get("exclude", [])
        if str(value).strip()
    }
    if not options.get("enabled", False) or not excluded_values:
        return tables, {
            "enabled": bool(options.get("enabled", False)),
            "excluded_values": sorted(excluded_values),
            "excluded_rows_by_table": {},
            "policy": "No hospital-level exclusion was applied.",
        }

    filtered = {}
    excluded_rows = {}
    source_rows = {}
    for name, frame in tables.items():
        column = next((candidate for candidate in ("centro", "hospital", "hospital_cohort") if candidate in frame.columns), None)
        source_rows[name] = int(len(frame))
        if column is None:
            filtered[name] = frame
            continue
        values = frame[column].astype("string").str.strip().str.casefold()
        mask = values.isin(excluded_values)
        excluded_rows[name] = int(mask.sum())
        filtered[name] = frame.loc[~mask].copy()
    return filtered, {
        "enabled": True,
        "excluded_values": sorted(excluded_values),
        "excluded_rows_by_table": excluded_rows,
        "source_rows_by_table": source_rows,
        "policy": "Configured hospital values were excluded from every loaded table containing centro/hospital before feature preprocessing.",
    }


def clean_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    text_columns = result.select_dtypes(include=["object"]).columns
    result[text_columns] = result[text_columns].replace(r"^\s*$", np.nan, regex=True)
    return result


def normalize_sex(value: Any) -> int | float:
    """Encode sex for modelling: M=1, F=0."""
    normalized = normalize_text(value)
    if normalized in {"hombre", "m", "male"}:
        return 1
    if normalized in {"mujer", "f", "female"}:
        return 0
    return np.nan


def first_notna(values: pd.Series) -> Any:
    valid = values.dropna()
    return valid.iloc[0] if not valid.empty else np.nan


def sorted_unique_list(values: pd.Series) -> list[str]:
    labels = sorted({str(value) for value in values.dropna() if str(value).strip()})
    return labels


def list_literal(values: Iterable[str]) -> str:
    return repr(sorted({str(value) for value in values if str(value).strip()}))



def duplicate_key_groups(df: pd.DataFrame, keys: list[str]) -> int:
    if df.empty:
        return 0
    duplicated = df.duplicated(subset=keys, keep=False)
    return int(df.loc[duplicated, keys].drop_duplicates().shape[0])


def keep_first_hemoculture_with_buffer(
    df: pd.DataFrame,
    *,
    buffer_days: int = HEMOCULTURE_PRE_ADMISSION_BUFFER_DAYS,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Return one selected hemoculture row per record_id + fecha_ingreso.

    Selection rule:
    - eligible hemocultures satisfy fecha_hemocultivo >= fecha_ingreso - buffer_days
    - among eligible hemocultures, keep the earliest fecha_hemocultivo

    Rows without fecha_ingreso or fecha_hemocultivo cannot define the requested ML
    episode key and are excluded from the selected base cohort.
    """
    if df.empty:
        return df.copy(), {
            "input_rows": 0,
            "rows_missing_required_dates": 0,
            "rows_before_buffer": 0,
            "selected_rows": 0,
            "selected_admissions": 0,
        }

    work = df.copy()
    work["fecha_ingreso"] = pd.to_datetime(work["fecha_ingreso"], errors="coerce")
    work["fecha_hemocultivo"] = pd.to_datetime(work["fecha_hemocultivo"], errors="coerce")

    required_ok = work["record_id"].notna() & work["fecha_ingreso"].notna() & work["fecha_hemocultivo"].notna()
    rows_missing_required_dates = int((~required_ok).sum())
    work = work.loc[required_ok].copy()

    lower_bound = work["fecha_ingreso"] - pd.to_timedelta(buffer_days, unit="D")
    eligible = work["fecha_hemocultivo"] >= lower_bound
    rows_before_buffer = int((~eligible).sum())
    work = work.loc[eligible].copy()

    # Stable deterministic choice: earliest hemoculture; ties resolved by original row order.
    work["__original_order"] = np.arange(len(work))
    work = work.sort_values(
        ["record_id", "fecha_ingreso", "fecha_hemocultivo", "__original_order"]
    )
    selected = work.drop_duplicates(subset=BASE_ADMISSION_KEYS, keep="first").drop(columns="__original_order")

    stats = {
        "input_rows": int(len(df)),
        "rows_missing_required_dates": rows_missing_required_dates,
        "rows_before_buffer": rows_before_buffer,
        "selected_rows": int(len(selected)),
        "selected_admissions": int(selected[BASE_ADMISSION_KEYS].drop_duplicates().shape[0]),
    }
    return selected, stats


def validate_result(result: PreprocessResult) -> PreprocessResult:
    missing = [key for key in result.log.merge_keys if key not in result.df.columns]
    if missing:
        raise ValueError(f"{result.log.table_name} missing merge keys: {missing}")
    duplicate_groups = duplicate_key_groups(result.df, result.log.merge_keys)
    result.log.validation_checks.append(f"duplicate_merge_key_groups:{duplicate_groups}")
    if duplicate_groups:
        result.log.warnings.append(
            f"{duplicate_groups} duplicated groups for merge keys {result.log.merge_keys}"
        )
    result.log.validation_checks.append(f"row_count:{len(result.df)}")
    return result


def normalize_merge_key_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure merge keys have identical dtypes in all preprocessed tables."""
    df = df.copy()
    if "record_id" in df.columns:
        df["record_id"] = pd.to_numeric(df["record_id"], errors="coerce").astype("Int64")
    for column in ["fecha_ingreso", "fecha_hemocultivo"]:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce").dt.normalize()
    return df


def preprocess_paciente(tables: dict[str, pd.DataFrame], metadata: dict[str, str]) -> PreprocessResult:
    source = clean_missing_values(tables["paciente"])
    df = source.copy()
    df["sexo"] = df["sexo"].map(normalize_sex)
    df["fecha_nacimiento"] = pd.to_datetime(df["fecha_nacimiento"], errors="coerce")
    log = finalize_log(table_name="paciente", input_df=source, output_df=df, merge_keys=["record_id"])
    attach_metadata(log, metadata)
    add_change(
        log,
        "recoded_variables",
        source="sexo",
        target="sexo",
        how="normalize Hombre/Mujer/M/F values to binary sexo: M=1, F=0",
    )
    return validate_result(PreprocessResult(df=df, log=log))


def preprocess_episodio_ingreso(
    tables: dict[str, pd.DataFrame], metadata: dict[str, str], config: dict[str, Any]
) -> PreprocessResult:
    source = clean_missing_values(tables["episodio_ingreso"])
    df = source.copy()
    for column in ["fecha_ingreso", "fecha_alta", "fecha_hemocultivo", "fecha_mortalidad"]:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")

    # Original notebook logic: when duplicate admission rows exist, keep the row
    # with the largest observed days-to-mortality or days-to-ICU signal.
    if {"dias_hemocultivo_mortalidad", "dias_hemocultivo_ingresoUCI"}.issubset(df.columns):
        df["priority_days"] = np.where(
            df["dias_hemocultivo_mortalidad"].notna(),
            df["dias_hemocultivo_mortalidad"],
            df["dias_hemocultivo_ingresoUCI"],
        )
        df = (
            df.sort_values(["record_id", "fecha_ingreso", "priority_days"], ascending=[True, True, False])
            .drop_duplicates(subset=BASE_ADMISSION_KEYS, keep="first")
            .drop(columns="priority_days")
        )

    # Enforce one ML episode per admission: choose the first hemoculture since admission,
    # allowing a 2-day pre-admission buffer.
    buffer_days = hemoculture_buffer_days(config)
    df, selection_stats = keep_first_hemoculture_with_buffer(
        df,
        buffer_days=buffer_days,
    )

    if {"fecha_ingreso", "fecha_alta"}.issubset(df.columns):
        df["duracion_hospitalizacion"] = (
            df["fecha_alta"] - df["fecha_ingreso"]
        ).dt.days

    # Create independent mortality-window targets for benchmark jobs.
    # Non-negative windows avoid labelling impossible deaths before the reference date as positives.
    df = create_mortality_targets(df, config)
    df = create_hospitalization_duration_flags(df)

    if "en_uci_antes_del_hemocultivo" in df.columns:
        df["en_uci_antes_del_hemocultivo"] = df["en_uci_antes_del_hemocultivo"].fillna(0)
    # Keep the SQLite/source spelling for this predictor. Values may be
    # numeric (0/1) or text (Si/No).
    ira_source = next(
        (column for column in ("IRAs_nosocomial", "IRAs_nosomial", "iras_nosocomial", "iras_nosomial")
         if column in df.columns),
        None,
    )
    if ira_source is not None:
        ira = df[ira_source].astype("string").str.strip().str.casefold()
        df["IRAs_nosocomial"] = pd.to_numeric(
            ira.replace({"si": "1", "sí": "1", "yes": "1", "true": "1",
                         "no": "0", "false": "0"}),
            errors="coerce",
        ).where(lambda values: values.isin([0, 1]))

    # Keep infection focus as model-ready dummy variables. The raw text column is
    # renamed to foco, one-hot encoded after aggregation, and then dropped.
    if "organo_aparato" in df.columns:
        df["foco"] = df["organo_aparato"].map(lambda v: normalize_text(v).replace(" ", "_") if not pd.isna(v) else np.nan)

    binary_columns = [
        "foco_controlable",
        "foco_controlado",
        "mortalidad",
        "mortalidad_any",
        "mortalidad_7_dias",
        "mortalidad_30_dias",
        "mortalidad_14_dias",
        "mortalidad_sqlite",
        "estancia_prolongada_7d",
        "estancia_prolongada_14d",
        "estancia_prolongada_30d",
        "uci_por_el_episodio",
        "en_uci_antes_del_hemocultivo",
        "mujer_gestante",
        "paciente_residencia",
        "IRAs_nosocomial",
    ]
    numeric_columns = [
        "dias_hemocultivo_mortalidad",
        "duracion_hospitalizacion",
        "duracion_UCI",
        "dias_hemocultivo_ingresoUCI",
        "dias_hemocultivo_salidaUCI",
    ]
    categorical_columns = [
        "fecha_alta",
        "control_foco",
        "fecha_mortalidad",
        "foco",
    ]
    agg: dict[str, Any] = {}
    agg.update({column: "max" for column in binary_columns if column in df.columns})
    agg.update({column: "max" for column in numeric_columns if column in df.columns})
    agg.update({column: first_notna for column in categorical_columns if column in df.columns})

    result = df.groupby(ADMISSION_KEYS, as_index=False, dropna=False).agg(agg)
    if "foco" in result.columns:
        foco_dummies = pd.get_dummies(result["foco"], prefix="foco", dtype=int)
        result = pd.concat([result.drop(columns=["foco"]), foco_dummies], axis=1)

    log = finalize_log(
        table_name="episodio_ingreso",
        input_df=source,
        output_df=result,
        merge_keys=ADMISSION_KEYS,
    )
    attach_metadata(log, metadata)
    add_change(
        log,
        "transformed_variables",
        source=source.columns.tolist(),
        target=result.columns.tolist(),
        how=(
            "deduplicate admissions using priority_days as in original notebook; select earliest "
            f"fecha_hemocultivo per record_id + fecha_ingreso using >= fecha_ingreso - {buffer_days} days buffer; "
            "preserve SQLite mortality values for audit, recompute benchmark mortalidad_7_dias, mortalidad_14_dias, and mortalidad_30_dias from admission date, and recode IRAs_nosocomial from 0/1 or Si/No"
        ),
    )
    add_change(
        log,
        "dropped_variables",
        source=["codigo_postal", "organo_aparato", "foco", "admission_id", "episode_key"],
        target=result.columns.tolist(),
        how="drop non-modelling identifiers/location and organ-system text fields from episode table",
    )
    log.metadata.update({f"hemoculture_selection_{k}": v for k, v in selection_stats.items()})
    log.notes.append(
        "ML unit is one row per record_id + fecha_ingreso + selected fecha_hemocultivo; "
        f"selection allows {buffer_days} pre-admission days."
    )
    log.validation_checks.append(
        "selected_hemoculture_duplicate_admissions:"
        f"{duplicate_key_groups(result, BASE_ADMISSION_KEYS)}"
    )
    return validate_result(PreprocessResult(df=result, log=log))


def preprocess_comorbilidad(tables: dict[str, pd.DataFrame], metadata: dict[str, str]) -> PreprocessResult:
    """Process comorbidity table using the original notebook recodes.

    Adds num_comorbilidades, fills hepatopathy indicators with 0,
    and drops free-text/detail variables not used for modelling.
    """
    source = clean_missing_values(tables["comorbilidad"])
    df = source.copy()
    df = normalize_merge_key_dtypes(df)

    dropped_detail_columns = [
        "tipo_hepatopatia",
        "causa_inmunosupresion",
        "tipo_cancer",
        "fecha_TOS",
        "fecha_TPH",
        "clasificacion_quemadura",
        "puntaje_child_pugh",
    ]

    for column, values in hepatopathy_features(df).items():
        df[column] = values

    cancer_sources = [
        column for column in (
            "neoplasia", "neoplasia_tratamiento_activo",
            "neoplasia_solida_metastasica", "neoplasia_solida_no_metastasica",
        ) if column in df
    ]
    if cancer_sources:
        values = df[cancer_sources].apply(
            lambda series: pd.to_numeric(
                series.astype("string").str.strip().str.lower().replace(
                    {"si": "1", "sí": "1", "yes": "1", "true": "1", "no": "0", "false": "0"}
                ), errors="coerce"
            )
        )
        positive = values.eq(1).any(axis=1)
        negative = values.notna().all(axis=1) & values.eq(0).all(axis=1)
        df["cancer_yes_no"] = pd.Series(np.nan, index=df.index).mask(negative, 0).mask(positive, 1)
    df = df.drop(columns=["has_cancer"], errors="ignore")

    df = df.drop(columns=[c for c in dropped_detail_columns if c in df.columns], errors="ignore")

    binary_cols = [
        c for c in df.columns
        if c not in ADMISSION_KEYS and c not in {"fecha_hemocultivo"}
        and c != "hepatopatia_yes_no"
        and not c.startswith("fecha_")
    ]
    for col in binary_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    comorbidity_cols = [
        c for c in binary_cols
        if c not in {"record_id", "fecha_ingreso", "fecha_hemocultivo"}
    ]
    if comorbidity_cols:
        df["num_comorbilidades"] = df[comorbidity_cols].fillna(0).sum(axis=1)

    agg: dict[str, Any] = {}
    for col in df.columns:
        if col in ADMISSION_KEYS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            agg[col] = "max"
        else:
            agg[col] = first_notna

    result = df.groupby(ADMISSION_KEYS, as_index=False, dropna=False).agg(agg)
    log = finalize_log(table_name="comorbilidad", input_df=source, output_df=result, merge_keys=ADMISSION_KEYS)
    attach_metadata(log, metadata)
    add_change(
        log,
        "created_variables",
        source=list(HEPATOPATHY_SOURCE_COLUMNS),
        target=["hepatopatia_yes_no", "num_comorbilidades"],
        how="derive hepatopathy indicators and count available comorbidity indicators",
    )
    add_change(
        log,
        "dropped_variables",
        source=dropped_detail_columns,
        target=result.columns.tolist(),
        how="drop detailed/free-text comorbidity descriptors not used by mortality model",
    )
    return validate_result(PreprocessResult(df=result, log=log))


def preprocess_simple_admission_table(
    tables: dict[str, pd.DataFrame],
    table_name: str,
    metadata: dict[str, str],
    *,
    binary_columns: list[str] | None = None,
    numeric_max_columns: list[str] | None = None,
    categorical_columns: list[str] | None = None,
) -> PreprocessResult:
    source = clean_missing_values(tables[table_name])
    df = source.copy()
    df["fecha_ingreso"] = pd.to_datetime(df["fecha_ingreso"], errors="coerce")
    if "fecha_hemocultivo" in df.columns:
        df["fecha_hemocultivo"] = pd.to_datetime(df["fecha_hemocultivo"], errors="coerce")
    agg: dict[str, Any] = {}
    for column in binary_columns or []:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
            agg[column] = "max"
    for column in numeric_max_columns or []:
        if column in df.columns:
            df[column] = pd.to_numeric(df[column], errors="coerce")
            agg[column] = "max"
    for column in categorical_columns or []:
        if column in df.columns:
            agg[column] = first_notna
    result = df.groupby(ADMISSION_KEYS, as_index=False, dropna=False).agg(agg)
    log = finalize_log(table_name=table_name, input_df=source, output_df=result, merge_keys=ADMISSION_KEYS)
    attach_metadata(log, metadata)
    add_change(
        log,
        "transformed_variables",
        source=source.columns.tolist(),
        target=result.columns.tolist(),
        how="aggregate to admission level using max for flags/numeric severity and first non-missing for categorical fields",
    )
    return validate_result(PreprocessResult(df=result, log=log))


def preprocess_signos_sintomas(tables: dict[str, pd.DataFrame], metadata: dict[str, str], config: dict[str, Any]) -> PreprocessResult:
    """Process symptoms and vital signs using the original notebook recodes."""
    source = clean_missing_values(tables["signos_sintomas"])
    df = source.copy()
    df = normalize_merge_key_dtypes(df)

    # Keep first hemoculture row per admission/table, then aggregate to selected key.
    df = df.sort_values(["record_id", "fecha_ingreso", "fecha_hemocultivo"])
    df = df.drop_duplicates(subset=ADMISSION_KEYS, keep="first")

    if "situacion_funcional_basal" in df.columns:
        df = df.drop(columns=["situacion_funcional_basal"])
    if "somnolencia_estupor_coma" in df.columns:
        df["somnolencia_estupor_coma"] = consciousness_flag(df["somnolencia_estupor_coma"])

    # Vital sign abnormality indicators from original notebook.
    if "temperatura" in df.columns:
        df["temperatura"] = pd.to_numeric(df["temperatura"], errors="coerce")
        df["hipertermia"] = np.where(df["temperatura"].isna(), np.nan, np.where(df["temperatura"] >= 38, 1, 0))
        df["hipotermia"] = np.where(df["temperatura"].isna(), np.nan, np.where(df["temperatura"] < 36, 1, 0))
    if {"tension_arterial_sist", "tension_arterial_diast"}.issubset(df.columns):
        df["tension_arterial_sist"] = pd.to_numeric(df["tension_arterial_sist"], errors="coerce")
        df["tension_arterial_diast"] = pd.to_numeric(df["tension_arterial_diast"], errors="coerce")
        missing_bp = df["tension_arterial_sist"].isna() | df["tension_arterial_diast"].isna()
        df["hipotension"] = np.where(
            missing_bp,
            np.nan,
            np.where((df["tension_arterial_sist"] <= 90) & (df["tension_arterial_diast"] <= 60), 1, 0),
        )
        df["hipertension"] = np.where(
            missing_bp,
            np.nan,
            np.where((df["tension_arterial_sist"] >= 140) & (df["tension_arterial_diast"] >= 90), 1, 0),
        )
    if "frecuencia_respiratoria" in df.columns:
        df["frecuencia_respiratoria"] = pd.to_numeric(df["frecuencia_respiratoria"], errors="coerce")
        df["taquipnea"] = np.where(df["frecuencia_respiratoria"].isna(), np.nan, np.where(df["frecuencia_respiratoria"] > 20, 1, 0))
    if "frec_cardiaca" in df.columns:
        df["frec_cardiaca"] = pd.to_numeric(df["frec_cardiaca"], errors="coerce")
        df["taquicardia"] = np.where(df["frec_cardiaca"].isna(), np.nan, np.where(df["frec_cardiaca"] > 90, 1, 0))
    # Normalize the source spelling variants to the single modelling column
    # used by the BactHeCom configuration. If more than one spelling exists,
    # retain the first non-missing value row by row.
    saturation_aliases = [
        column for column in ("saturacion_po2", "saturacion_pO2", "saturacion_o2", "saturacion_O2")
        if column in df.columns
    ]
    if saturation_aliases:
        df["saturacion_po2"] = (
            df[saturation_aliases]
            .apply(pd.to_numeric, errors="coerce")
            .bfill(axis=1)
            .iloc[:, 0]
        )
        duplicate_saturation_columns = [
            column for column in saturation_aliases if column != "saturacion_po2"
        ]
        df = df.drop(columns=duplicate_saturation_columns, errors="ignore")
        spo2_threshold = oxygen_saturation_threshold(df["saturacion_po2"], config)
        df["hipoxemia"] = np.where(
            df["saturacion_po2"].isna(),
            np.nan,
            np.where(df["saturacion_po2"] < spo2_threshold, 1, 0),
        )

    # Keep raw vital signs in the SQLite-derived output for schema parity with
    # the Excel-derived table. Their derived abnormality flags are retained as
    # additional variables; filtering/model policy decides downstream usage.

    agg: dict[str, Any] = {}
    for col in df.columns:
        if col in ADMISSION_KEYS:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            agg[col] = "max"
        else:
            agg[col] = first_notna
    result = df.groupby(ADMISSION_KEYS, as_index=False, dropna=False).agg(agg)

    log = finalize_log(table_name="signos_sintomas", input_df=source, output_df=result, merge_keys=ADMISSION_KEYS)
    attach_metadata(log, metadata)
    add_change(
        log,
        "created_variables",
        source=["symptoms", "vital_signs"],
        target=["hipertermia", "hipotermia", "hipotension", "hipertension", "taquipnea", "taquicardia", "hipoxemia"],
        how="derive vital-sign abnormalities while preserving missing measurements",
    )
    add_change(
        log,
        "dropped_variables",
        source=["situacion_funcional_basal"],
        target=result.columns.tolist(),
        how="drop functional-baseline text after deriving clinical abnormality flags; retain raw vital signs for schema parity",
    )
    return validate_result(PreprocessResult(df=result, log=log))


def preprocess_laboratorio(tables: dict[str, pd.DataFrame], metadata: dict[str, str], config: dict[str, Any]) -> PreprocessResult:
    source = clean_missing_values(tables["laboratorio"])
    df = source.copy()
    df["fecha_ingreso"] = pd.to_datetime(df["fecha_ingreso"], errors="coerce")
    if "fecha_hemocultivo" in df.columns:
        df["fecha_hemocultivo"] = pd.to_datetime(df["fecha_hemocultivo"], errors="coerce")
    lab_columns = [
        column
        for column in df.columns
        if column not in {"record_id", "centro", "fecha_ingreso", "fecha_hemocultivo"}
    ]
    for column in lab_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    # HUVH reports the CBC in cells/uL and CRP on a scale ten times larger than
    # the common BactHeCom convention.  HURyC values are now corrected in the
    # v4 SQLite source, so only the outstanding HUVH CRP correction remains.
    corrections = []
    for rule in merged_csv_options(config).get("laboratory_corrections", []) or []:
        hospital = str(rule.get("hospital", "")).strip().casefold()
        column = rule.get("column")
        operation = rule.get("operation")
        if hospital not in {"vh", "huvh"} or column not in df.columns:
            continue
        if operation != "multiply":
            raise ValueError(f"Unsupported SQLite laboratory correction operation: {operation}")
        factor = float(rule["value"])
        hospital_mask = df["centro"].astype("string").str.strip().str.casefold().isin(["vh", "huvh"])
        changed = hospital_mask & df[column].notna()
        before = df.loc[changed, column].copy()
        df.loc[changed, column] = df.loc[changed, column] * factor
        corrections.append({
            "hospital": hospital,
            "column": column,
            "operation": operation,
            "value": factor,
            "changed_rows": int(changed.sum()),
            "before_min": float(before.min()) if not before.empty else None,
            "before_max": float(before.max()) if not before.empty else None,
            "after_min": float(df.loc[changed, column].min()) if changed.any() else None,
            "after_max": float(df.loc[changed, column].max()) if changed.any() else None,
            "reason": rule.get("reason"),
        })

    negative_to_nan = config.get("features", {}).get("laboratory", {}).get("negative_values_to_nan", True)
    if negative_to_nan:
        for column in lab_columns:
            df.loc[df[column] < 0, column] = np.nan

    # Sex is only used for the sex-specific haemoglobin threshold and is not
    # carried into the laboratory feature aggregation.
    patient = clean_missing_values(tables.get("paciente", pd.DataFrame()))
    if {"record_id", "sexo"}.issubset(patient.columns):
        patient_columns = ["record_id", "sexo"]
        age_column = next((column for column in ["edad", "age"] if column in patient.columns), None)
        if age_column:
            patient_columns.append(age_column)
        sex_map = patient[patient_columns].copy()
        sex_map["__sexo_for_anemia"] = sex_map["sexo"].map(normalize_sex)
        aggregations = {"__sexo_for_anemia": first_notna}
        if age_column:
            sex_map["__age_for_laboratory"] = pd.to_numeric(sex_map[age_column], errors="coerce")
            aggregations["__age_for_laboratory"] = first_notna
        elif "fecha_nacimiento" in patient.columns:
            birth_map = patient[["record_id", "fecha_nacimiento"]].copy()
            birth_map["__birth_date_for_laboratory"] = pd.to_datetime(
                birth_map["fecha_nacimiento"], errors="coerce"
            )
            birth_map = birth_map.groupby("record_id", as_index=False, dropna=False)[
                "__birth_date_for_laboratory"
            ].agg(first_notna)
            df = df.merge(birth_map, on="record_id", how="left", validate="many_to_one")
            age_years = (df["fecha_ingreso"] - df["__birth_date_for_laboratory"]).dt.days / 365.2425
            df["__age_for_laboratory"] = np.floor(age_years).where(
                df["__birth_date_for_laboratory"].notna()
            )
        sex_map = sex_map.groupby("record_id", as_index=False, dropna=False).agg(aggregations)
        df = df.merge(sex_map, on="record_id", how="left", validate="many_to_one")
    else:
        df["__sexo_for_anemia"] = np.nan
        df["__age_for_laboratory"] = np.nan
    df, laboratory_binary_descriptions = create_laboratory_binary_features(df, config)

    # Laboratory transformations are now config-driven.
    # By default, raw values are preserved for tree-based models; selected skewed
    # biomarkers can be log1p-transformed through preprocess_bacthecom.yml.
    log1p_columns, _skip_columns = choose_lab_transform_columns(lab_columns, config)
    for column in lab_columns:
        if column in log1p_columns:
            df[column] = np.log1p(df[column])

    # Keep one normalized value per lab feature. Do not create *_mean / *_max
    # features and do not add laboratorio_n_rows; those summaries are not
    # meaningful for this mortality model.
    binary_columns = list(laboratory_binary_descriptions)
    aggregation = {column: first_notna for column in lab_columns}
    aggregation.update({column: "max" for column in binary_columns})
    result = df.groupby(ADMISSION_KEYS, as_index=False, dropna=False).agg(aggregation)
    log = finalize_log(table_name="laboratorio", input_df=source, output_df=result, merge_keys=ADMISSION_KEYS)
    attach_metadata(log, metadata)
    log.metadata["hospital_specific_laboratory_corrections"] = {
        "rules": corrections,
        "policy": "Only the outstanding HUVH CRP correction is applied (multiply by 10) before aggregation and numeric export; v4 SQLite laboratory values are otherwise used as supplied.",
    }
    log.metadata["laboratory_binary_features"] = laboratory_binary_descriptions
    if binary_columns:
        add_change(
            log, "created_variables",
            source=sorted({details["original"] for details in laboratory_binary_descriptions.values()}),
            target=binary_columns,
            how="derive missing-preserving clinical laboratory flags before configured log transformations and aggregate each flag with max across laboratory rows",
            variable_type="binary",
            descriptions={name: str(details) for name, details in laboratory_binary_descriptions.items()},
        )
    add_change(
        log,
        "transformed_variables",
        source=lab_columns,
        target=[column for column in result.columns if column not in ADMISSION_KEYS],
        how="apply config-driven laboratory transformations and collapse to one value per selected hemoculture using first non-missing value; no *_mean, *_max, or row-count features",
    )
    return validate_result(PreprocessResult(df=result, log=log))


def preprocess_episodio_uci(tables: dict[str, pd.DataFrame], metadata: dict[str, str]) -> PreprocessResult:
    source = clean_missing_values(tables["episodio_uci"])
    df = source.copy()
    for column in ["fecha_ingreso", "fecha_ingreso_UCI", "fecha_hemocultivo"]:
        if column in df.columns:
            df[column] = pd.to_datetime(df[column], errors="coerce")
    grouped = df.groupby(ADMISSION_KEYS, as_index=False, dropna=False)
    result = grouped.agg(
        fecha_ingreso_UCI=("fecha_ingreso_UCI", "min"),
    )
    result["has_uci_record"] = 1
    log = finalize_log(table_name="episodio_uci", input_df=source, output_df=result, merge_keys=ADMISSION_KEYS)
    attach_metadata(log, metadata)
    add_change(
        log,
        "created_variables",
        source=["fecha_ingreso_UCI"],
        target=["fecha_ingreso_UCI", "has_uci_record"],
        how="collapse ICU rows to admission level and flag admissions with ICU records",
    )
    return validate_result(PreprocessResult(df=result, log=log))


def preprocess_episodio_infeccion(
    tables: dict[str, pd.DataFrame], metadata: dict[str, str], config: dict[str, Any]
) -> PreprocessResult:
    """Process infection episodes using the original BactHeCom microorganism logic.

    Keeps only the first blood-culture date per admission for the current episode,
    derives microorganism groups and previous-episode summaries, and returns one
    row per record_id + fecha_ingreso + selected fecha_hemocultivo.
    """
    source = clean_missing_values(tables["episodio_infeccion"])
    df = source.copy()
    df["fecha_ingreso"] = pd.to_datetime(df["fecha_ingreso"], errors="coerce")
    df["fecha_cultivo"] = pd.to_datetime(df["fecha_cultivo"], errors="coerce")
    df["fecha_hemocultivo"] = df["fecha_cultivo"]

    df = df.sort_values(["record_id", "fecha_ingreso", "fecha_cultivo", "episode_id"])
    df["microorganismo_recoded"] = df["microorganismo"].map(microorganism_species_label)
    df["microorganismo_group"] = df["microorganismo"].map(classify_microorganism)
    df["resistance_mechanism"] = df["fenotipo_resistencia"].fillna("NEGATIVE")
    df.loc[df["resistance_mechanism"].astype(str).str.strip().eq(""), "resistance_mechanism"] = "NEGATIVE"
    df["blood_culture"] = df["especimen"].fillna("").eq("Sangre").astype(int)
    df["days_culture_from_admission"] = (df["fecha_cultivo"] - df["fecha_ingreso"]).dt.days
    df["infection_before_admission"] = (df["days_culture_from_admission"] < 0).astype(int)
    df["infection_same_day_admission"] = (df["days_culture_from_admission"] == 0).astype(int)
    df["infection_after_admission"] = (df["days_culture_from_admission"] > 0).astype(int)

    blood = df.loc[df["blood_culture"].eq(1)].copy()
    buffer_days = hemoculture_buffer_days(config)
    current, selection_stats = keep_first_hemoculture_with_buffer(
        blood,
        buffer_days=buffer_days,
    )
    selected_keys = current[ADMISSION_KEYS].drop_duplicates()
    current_rows = blood.merge(selected_keys, on=ADMISSION_KEYS, how="inner")

    # Resolve the complete organism set per current hemoculture before creating
    # categorical/presence features. Without this step, SQLite input could
    # preserve composite organism labels that the YAML clinical rule is meant
    # to collapse to its configured label (or to ``polimicrobiano``).
    episode_organisms = current_rows.groupby(ADMISSION_KEYS, as_index=False, dropna=False).agg(
        microorganismo_raw=("microorganismo", lambda values: " + ".join(sorted_unique_list(values)))
    )
    clinical_resolution, clinical_audit = resolve_polymicrobial_episodes(
        episode_organisms["microorganismo_raw"],
        microbiology_options(config),
    )
    episode_organisms = pd.concat([episode_organisms, clinical_resolution], axis=1)
    episode_organisms["microorganismo_group_resolved"] = episode_organisms["microorganismo_recoded"].map(
        lambda value: "Polimicrobiano" if str(value).casefold() == "polimicrobiano"
        else classify_microorganism(value)
    )

    grouped = current_rows.groupby(ADMISSION_KEYS, as_index=False, dropna=False)
    result = grouped.agg(
        episode_id=("episode_id", lambda x: ", ".join(map(str, pd.Series(x).dropna().unique()))),
        area_hosp=("area_hosp", first_notna),
        id_cultivo=("id_cultivo", lambda x: ", ".join(sorted_unique_list(x))),
        especimen=("especimen", first_notna),
        microorganismo_group=("microorganismo_group", lambda x: ", ".join(sorted(set(filter(None, map(str, x.dropna())))))),
        fenotipo_resistencia=("resistance_mechanism", lambda x: ", ".join(sorted(set(filter(None, map(str, x.dropna()))))) or "NEGATIVE"),
        microorganismo_recoded=("microorganismo_recoded", lambda x: ", ".join(sorted(set(filter(None, map(str, x.dropna())))))),
        organism_count=("microorganismo", lambda values: len(set(values.dropna()))),
        organism_list=("microorganismo", lambda values: list_literal(sorted_unique_list(values))),
        resistance_mechanism_labels=("resistance_mechanism", lambda values: list_literal(label for label in values if label != "NEGATIVE")),
        fecha_cultivo_min=("fecha_cultivo", "min"),
        fecha_cultivo_max=("fecha_cultivo", "max"),
    )

    # Replace raw multi-organism episode labels with the adjudicated clinical
    # representation before deriving microbiology dummy variables.
    result = result.drop(columns=["microorganismo_recoded", "microorganismo_group"], errors="ignore")
    result = result.merge(
        episode_organisms[
            ADMISSION_KEYS + [
                "microorganismo_recoded",
                "microorganismo_clinical_rule_status",
                "microorganismo_combination_key",
                "microorganismo_group_resolved",
            ]
        ],
        on=ADMISSION_KEYS,
        how="left",
    ).rename(columns={"microorganismo_group_resolved": "microorganismo_group"})

    # Compatibility names used by the Excel-derived modelling table. The
    # standardized SQLite path keeps the same clinical concepts but previously
    # exposed only ``microorganismo_*`` helper flags.
    microbiology_config = microbiology_options(config)
    organism_patterns = dict(microbiology_config.get("organism_patterns", {}))
    organism_patterns.update(
        microbiology_config.get("clinical_polymicrobial_resolution", {}).get(
            "resolved_organism_patterns", {}
        )
    )
    resolved_text = result["microorganismo_recoded"].map(
        lambda value: slug(value) if pd.notna(value) else ""
    )
    organism_hits = {}
    for label, pattern in organism_patterns.items():
        organism_hits[label] = resolved_text.str.contains(pattern, regex=True)
    legacy_organism_names = {
        "Ecoli": "Ecoli",
        "Klebsiella_p": "Klebsiella_p",
        "Pseudomonas_a": "Pseudomonas_a",
        "Staphylococcus_a": "Staphylococcus_a",
        "Acinetobacter_b": "Acinetobacter_b",
        "Enterobacter": "Enterobacter",
        "Otras_enterobacterias": "Otras_enterobacterias",
        "Polimicrobiano": "Polimicrobiano",
    }
    matched_any = pd.Series(False, index=result.index)
    for label, output_label in legacy_organism_names.items():
        values = organism_hits.get(label, pd.Series(False, index=result.index))
        result[f"infec_{output_label}"] = values.astype(float)
        matched_any |= values
    known_organism = resolved_text.ne("")
    result["infec_Other"] = (known_organism & ~matched_any).astype(float)

    # Current resistance indicators mirror the Excel microbiology feature
    # names, using phenotype text and explicit resistance annotations.
    current_phenotypes = current_rows.groupby(ADMISSION_KEYS, as_index=False, dropna=False).agg(
        __current_phenotype=("fenotipo_resistencia", lambda values: "; ".join(sorted_unique_list(values)))
    )
    result = result.merge(current_phenotypes, on=ADMISSION_KEYS, how="left")
    resistance_text = (
        result["__current_phenotype"].fillna("").map(slug)
        + "_"
        + result["microorganismo_recoded"].fillna("").map(slug)
    )
    phenotype_patterns = microbiology_config.get("phenotype_patterns", {})
    resistance_hit = {}
    for label, pattern in phenotype_patterns.items():
        resistance_hit[label] = resistance_text.str.contains(pattern, regex=True)
        result[f"resistant_{label}"] = resistance_hit[label].astype(float).where(known_organism)
    result["multiresistant"] = result.get(
        "resistant_MDR", pd.Series(0.0, index=result.index)
    )
    result["resistant_Other"] = pd.Series(0.0, index=result.index).where(known_organism)
    result["resistant_any"] = pd.DataFrame(
        [result[f"resistant_{label}"] for label in phenotype_patterns], index=phenotype_patterns
    ).T.max(axis=1).where(known_organism)
    result = result.drop(columns="__current_phenotype", errors="ignore")

    dummies = result["microorganismo_group"].str.get_dummies(sep=", ").add_prefix("microorganismo_")
    result = pd.concat([result, dummies], axis=1)

    def mechanism_target(values: pd.Series) -> str:
        labels = sorted({str(value) for value in values.dropna() if str(value) != "NEGATIVE" and str(value).strip()})
        if not labels:
            return "NEGATIVE"
        carbapenemase = {"KPC", "VIM", "OXA-48", "IMP"}
        if any(label in carbapenemase for label in labels):
            return "CARBAPENEMASE"
        if "CARB" in labels:
            return "CARB"
        if "MRSA" in labels:
            return "MRSA"
        if "BLEE" in labels:
            return "BLEE"
        if "MR" in labels:
            return "MR"
        return "OTHER_RESISTANCE"

    resistance_target = current_rows.groupby(ADMISSION_KEYS, as_index=False, dropna=False).agg(
        resistance_mechanism_target=("resistance_mechanism", mechanism_target)
    )
    result = result.merge(resistance_target, on=ADMISSION_KEYS, how="left")

    # Previous infection summaries relative to the current selected hemoculture.
    # Semantics for prev_infec_30d_yes_no / prev_infec_90d_yes_no:
    #   1   = at least one previous infection falls within the window
    #   0   = previous infection record(s) exist, but all are older than the window
    #   NaN = no previous infection record exists for that patient
    prev_records: list[dict[str, Any]] = []
    all_blood = blood.copy()

    for _, row in selected_keys.iterrows():
        rid = row["record_id"]
        ingreso = pd.to_datetime(row["fecha_ingreso"])
        hc = pd.to_datetime(row["fecha_hemocultivo"])

        # Any earlier blood-culture infection for the same patient is a previous
        # infection candidate. The time windows are measured against the current
        # selected hemoculture date, not against admission date.
        prev = all_blood.loc[
            all_blood["record_id"].eq(rid)
            & all_blood["fecha_cultivo"].notna()
            & (all_blood["fecha_cultivo"] < hc)
        ].copy()

        # Stable ordering: most recent previous infection first.
        prev = prev.sort_values(
            ["fecha_cultivo", "episode_id"],
            ascending=[False, True],
        )

        has_previous_record = not prev.empty
        has_previous_readmission = bool(
            has_previous_record
            and pd.to_datetime(prev["fecha_ingreso"], errors="coerce")
            .dt.normalize()
            .ne(ingreso.normalize())
            .fillna(False)
            .any()
        )
        days_since = (
            (hc - prev["fecha_cultivo"]).dt.days
            if has_previous_record
            else pd.Series(dtype=float)
        )

        groups = (
            sorted(set(prev["microorganismo_group"].dropna().astype(str)))
            if has_previous_record
            else []
        )
        species = (
            sorted(set(prev["microorganismo_recoded"].dropna().astype(str)))
            if has_previous_record
            else []
        )
        last_group = (
            prev["microorganismo_group"].dropna().astype(str).iloc[0]
            if has_previous_record and prev["microorganismo_group"].notna().any()
            else ""
        )
        had_res = (
            float(
                prev["resistance_mechanism"]
                .fillna("NEGATIVE")
                .ne("NEGATIVE")
                .any()
            )
            if has_previous_record
            else np.nan
        )

        previous_text = " ".join([*species, *prev["resistance_mechanism"].fillna("").astype(str).tolist()])
        previous_normalized = slug(previous_text)
        previous_organism_flags = {
            "Escherichia_coli": bool(re.search(r"(?:escherichia|e)_coli", previous_normalized)),
            "Klebsiella_p": bool(re.search(r"(?:klebsiella|k)_pneumoniae", previous_normalized)),
            "Pseudomonas_a": bool(re.search(r"(?:pseudomonas|p)_aeruginosa", previous_normalized)),
            "Staphylococcus_a": bool(re.search(r"(?:staphylococcus|s)_aureus", previous_normalized)),
            "Acinetobacter_b": bool(re.search(r"(?:acinetobacter|a)_bauman{1,2}ii", previous_normalized)),
            "Enterobacter": "enterobacter" in previous_normalized,
            "Other": bool(previous_normalized) and not any(groups),
        }
        phenotype_patterns = microbiology_options(config).get("phenotype_patterns", {})
        previous_resistance_flags = {
            label: bool(re.search(pattern, previous_normalized))
            for label, pattern in phenotype_patterns.items()
        }

        rec = {
            "record_id": rid,
            "fecha_ingreso": ingreso,
            "fecha_hemocultivo": hc,
            "previous_readmission": has_previous_readmission,
            "prev_episode_count": (
                int(prev["fecha_cultivo"].nunique())
                if has_previous_record
                else np.nan
            ),
            "had_resistance_prev": had_res,
            "prev_infec_30d_counts": (
                float(prev.loc[(days_since > 0) & (days_since <= 30), "fecha_cultivo"].nunique())
                if has_previous_record else np.nan
            ),
            "prev_infec_90d_counts": (
                float(prev.loc[(days_since > 0) & (days_since <= 90), "fecha_cultivo"].nunique())
                if has_previous_record else np.nan
            ),
            "prev_infec_30d_yes_no": (
                float(((days_since > 0) & (days_since <= 30)).any())
                if has_previous_record
                else np.nan
            ),
            "prev_infec_90d_yes_no": (
                float(((days_since > 0) & (days_since <= 90)).any())
                if has_previous_record
                else np.nan
            ),
            "prev_infec_Escherichia_coli": float(previous_organism_flags["Escherichia_coli"]) if has_previous_record else np.nan,
            "prev_infec_Klebsiella_p": float(previous_organism_flags["Klebsiella_p"]) if has_previous_record else np.nan,
            "prev_infec_Pseudomonas_a": float(previous_organism_flags["Pseudomonas_a"]) if has_previous_record else np.nan,
            "prev_infec_Staphylococcus_a": float(previous_organism_flags["Staphylococcus_a"]) if has_previous_record else np.nan,
            "prev_infec_Acinetobacter_b": float(previous_organism_flags["Acinetobacter_b"]) if has_previous_record else np.nan,
            "prev_infec_Enterobacter": float(previous_organism_flags["Enterobacter"]) if has_previous_record else np.nan,
            "prev_infec_Other": float(previous_organism_flags["Other"]) if has_previous_record else np.nan,
            "prev_infec_positive_slots": float(prev["fecha_cultivo"].nunique()) if has_previous_record else np.nan,
            "prev_infec_yes_no": float(has_previous_record) if has_previous_record else np.nan,
            "prev_resist_BLEE": float(previous_resistance_flags.get("BLEE", False)) if has_previous_record else np.nan,
            "prev_resist_AMPC": float(previous_resistance_flags.get("AMPC", False)) if has_previous_record else np.nan,
            "prev_resist_CARB": float(previous_resistance_flags.get("CARB", False)) if has_previous_record else np.nan,
            "prev_resist_MRSA": float(previous_resistance_flags.get("MRSA", False)) if has_previous_record else np.nan,
            "prev_resist_MDR": float(previous_resistance_flags.get("MDR", False)) if has_previous_record else np.nan,
            "prev_resist_yes_no": float(had_res) if has_previous_record else np.nan,
        }
        prev_records.append(rec)

    if prev_records:
        prev_df = pd.DataFrame(prev_records)

        result = result.merge(prev_df, on=ADMISSION_KEYS, how="left")

    # A missing previous-history row means no recorded prior event for every
    # hospital that supplied the previous-history table. RS/HURS did not
    # submit that table, so its missingness remains informative and is preserved.
    hospital_values = result.get("centro", pd.Series(pd.NA, index=result.index))
    non_rs = ~hospital_values.astype("string").str.strip().str.casefold().isin(["rs", "hurs"])
    no_previous = result.get("prev_episode_count", pd.Series(np.nan, index=result.index)).isna()
    zero_previous_columns = [
        column for column in result.columns
        if (
            column.startswith(("prev_infec_", "prev_resist_"))
            or column in {"prev_episode_count", "had_resistance_prev"}
        )
    ]
    zero_previous_mask = non_rs & no_previous
    if zero_previous_columns:
        result.loc[zero_previous_mask, zero_previous_columns] = 0.0
    result["has_had_resistance"] = (
        result.get("had_resistance_prev", pd.Series(0, index=result.index)).fillna(0).astype(int).eq(1)
        | result["fenotipo_resistencia"].fillna("NEGATIVE").astype(str).str.strip().ne("NEGATIVE")
    ).astype(int)

    log = finalize_log(
        table_name="episodio_infeccion",
        input_df=source,
        output_df=result,
        merge_keys=ADMISSION_KEYS,
    )
    attach_metadata(log, metadata)
    add_change(
        log,
        "created_variables",
        source=["microorganismo", "fenotipo_resistencia", "especimen", "fecha_cultivo"],
        target=[
            "microorganismo_recoded", "microorganismo_group", "microorganismo_*",
            "prev_*", "has_had_resistance", "resistance_mechanism_target",
        ],
        how="reproduce original notebook microorganism grouping, first blood culture selection, and previous episode summary features",
    )
    log.metadata.update({f"infection_hemoculture_selection_{k}": v for k, v in selection_stats.items()})
    log.metadata["previous_infection_zero_policy"] = {
        "rows_zeroed": int(zero_previous_mask.sum()),
        "columns": zero_previous_columns,
        "exception": "RS/HURS retains reconstructed SQLite history only when an earlier admission exists; otherwise previous-history fields remain missing.",
    }
    log.metadata["clinical_polymicrobial_resolution"] = clinical_audit
    return validate_result(PreprocessResult(df=result, log=log))


def preprocess_antibiotics(
    tables: dict[str, pd.DataFrame],
    infection_result: PreprocessResult,
    metadata: dict[str, str],
    config: dict[str, Any],
) -> PreprocessResult:
    """Recreate prior-antibiotic family flags from standardized SQLite rows."""
    selected = infection_result.df[ADMISSION_KEYS].drop_duplicates().copy()
    selected["fecha_ingreso"] = pd.to_datetime(selected["fecha_ingreso"], errors="coerce")
    selected["fecha_hemocultivo"] = pd.to_datetime(selected["fecha_hemocultivo"], errors="coerce")
    result = selected.copy()
    settings = merged_csv_options(config)
    groups = settings.get("antibiotic_family_groups", {})
    broad_names = list(dict.fromkeys(groups.values())) or ["Otros_no_clasificados"]
    for name in broad_names:
        result[f"prev_antib_{name}"] = np.nan
    result["prev_antib_yes_no"] = np.nan
    result["prev_antib_num_exposiciones"] = np.nan
    result["prev_antib_num_familias"] = np.nan
    result["prev_antib_30d_yes_no"] = np.nan

    source = tables.get("tto_antimicrobiano")
    infection = tables.get("episodio_infeccion")
    if source is None or infection is None or source.empty or infection.empty:
        log = finalize_log(table_name="tto_antimicrobiano", input_df=source if source is not None else result, output_df=result, merge_keys=ADMISSION_KEYS)
        attach_metadata(log, metadata)
        log.validation_checks.append("empirical_treatment_source_unavailable:zero_filled_features")
        return validate_result(PreprocessResult(result, log))

    tx = clean_missing_values(source.copy())
    inf = clean_missing_values(infection.copy())
    required_treatment_columns = {
        "episode_id", "tipo_tratamiento", "antimicrobiano", "atc",
        "fecha_inicio", "numero_tratamiento",
        "dosis", "via_administracion",
    }
    missing_treatment_columns = sorted(required_treatment_columns - set(tx.columns))
    required_infection_columns = {"episode_id", "record_id", "fecha_ingreso", "fecha_cultivo"}
    missing_infection_columns = sorted(required_infection_columns - set(inf.columns))
    if missing_treatment_columns or missing_infection_columns:
        log = finalize_log(table_name="tto_antimicrobiano_empirico", input_df=source, output_df=result, merge_keys=ADMISSION_KEYS)
        attach_metadata(log, metadata)
        if missing_treatment_columns:
            log.validation_checks.append(f"missing_treatment_columns:{','.join(missing_treatment_columns)}")
        if missing_infection_columns:
            log.validation_checks.append(f"missing_infection_columns:{','.join(missing_infection_columns)}")
        log.validation_checks.append("empirical_treatment_source_invalid:zero_filled_features")
        return validate_result(PreprocessResult(result, log))
    inf["fecha_ingreso"] = pd.to_datetime(inf["fecha_ingreso"], errors="coerce")
    inf["fecha_cultivo"] = pd.to_datetime(inf["fecha_cultivo"], errors="coerce")

    # Only hospitals with a submitted previous-treatment table use the
    # current-episode treatment logic. RS/HURS prior antibiotic fields remain
    # unavailable because Hoja1 does not contain reliable treatment history.
    # ``centro`` is intentionally not carried by the infection feature result
    # itself. Recover it from the admission table for the selected episodes.
    admission = tables.get("episodio_ingreso")
    if admission is not None and "centro" in admission.columns:
        admission_keys = admission[ADMISSION_KEYS + ["centro"]].drop_duplicates().copy()
        admission_keys["fecha_ingreso"] = pd.to_datetime(admission_keys["fecha_ingreso"], errors="coerce")
        admission_keys["fecha_hemocultivo"] = pd.to_datetime(admission_keys["fecha_hemocultivo"], errors="coerce")
        selected_with_hospital = selected.merge(
            admission_keys,
            on=ADMISSION_KEYS,
            how="left",
        )
    else:
        selected_with_hospital = selected.copy()
        selected_with_hospital["centro"] = pd.NA
    selected_with_hospital["fecha_ingreso"] = pd.to_datetime(
        selected_with_hospital["fecha_ingreso"], errors="coerce"
    )
    rs_targets = selected_with_hospital.loc[
        selected_with_hospital["centro"].astype("string").str.strip().str.casefold().isin(["rs", "hurs"])
    ].copy()
    other_targets = selected_with_hospital.loc[~selected_with_hospital.index.isin(rs_targets.index)].copy()

    current_links = inf.merge(
        other_targets[["record_id", "fecha_ingreso", "fecha_hemocultivo"]],
        on=["record_id", "fecha_ingreso"],
        how="inner",
    )
    current_links = current_links.loc[
        current_links["fecha_cultivo"].eq(current_links["fecha_hemocultivo"])
    ]
    current_links = current_links[["episode_id", *ADMISSION_KEYS]]

    links = current_links.drop_duplicates()
    if links.empty:
        log = finalize_log(table_name="tto_antimicrobiano", input_df=source, output_df=result, merge_keys=ADMISSION_KEYS)
        attach_metadata(log, metadata)
        return validate_result(PreprocessResult(result, log))
    tx = tx.merge(links, on="episode_id", how="inner")
    tx["fecha_inicio"] = pd.to_datetime(tx.get("fecha_inicio"), errors="coerce")
    tx["fecha_fin"] = pd.to_datetime(tx.get("fecha_fin"), errors="coerce")
    treatment_groups = {
        key: group
        for key, group in tx.groupby(ADMISSION_KEYS, sort=False, dropna=False)
    }

    aliases = settings.get("antibiotic_aliases", {})
    atc_names = settings.get("antibiotic_atc_names", {})
    mapping = {}
    domain = config.get("domain", {}).get("antimicrobial_groups", [])
    for entry in domain:
        if len(entry) < 3:
            continue
        source_name, family, english = entry
        for name in (source_name, english):
            if name and str(name).lower() != "null":
                mapping[aliases.get(slug(name), slug(name))] = groups.get(family, family)
    for key, family in groups.items():
        mapping[aliases.get(slug(key), slug(key))] = family

    for idx, row in result.iterrows():
        current = treatment_groups.get(tuple(row[key] for key in ADMISSION_KEYS))
        if current is not None:
            current = current.copy()
        if current is None or current.empty:
            continue
        culture_date = row["fecha_hemocultivo"]
        current["eligible"] = (
            current["fecha_inicio"].lt(culture_date)
            | (current["fecha_inicio"].isna() & (current["fecha_fin"].lt(culture_date) | current["fecha_fin"].isna()))
        )
        current = current.loc[current["eligible"]]
        if current.empty:
            continue
        families = set()
        exposures = 0
        recent = False
        for _, treatment in current.iterrows():
            raw_name = str(treatment.get("antimicrobiano") or "")
            name = aliases.get(slug(raw_name), slug(raw_name))
            code = str(treatment.get("atc") or "").strip().upper()
            resolved = atc_names.get(code, name)
            family = mapping.get(resolved, "Otros_no_clasificados")
            broad = groups.get(family, family)
            column = f"prev_antib_{broad}"
            if column not in result:
                result[column] = np.nan
            result.at[idx, column] = 1.0
            families.add(broad)
            exposures += 1
            end_or_start = treatment["fecha_fin"] if pd.notna(treatment["fecha_fin"]) else treatment["fecha_inicio"]
            if pd.notna(end_or_start) and 0 < (culture_date - end_or_start).days <= 30:
                recent = True
        result.at[idx, "prev_antib_yes_no"] = 1.0
        result.at[idx, "prev_antib_num_exposiciones"] = float(exposures)
        result.at[idx, "prev_antib_num_familias"] = float(len(families))
        result.at[idx, "prev_antib_30d_yes_no"] = float(recent)

    log = finalize_log(table_name="tto_antimicrobiano", input_df=source, output_df=result, merge_keys=ADMISSION_KEYS)
    attach_metadata(log, metadata)
    add_change(log, "created_variables", source=list(source.columns), target=result.columns.tolist(),
               how="derive prior antibiotic family exposure, counts and 30-day recency from tto_antimicrobiano before the selected hemoculture")
    return validate_result(PreprocessResult(result, log))


def _empirical_interval_hours(value: Any) -> float:
    """Convert common interval representations to hours."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    text = normalize_text(value)
    if not text:
        return np.nan
    match = re.search(r"(\d+(?:[.,]\d+)?)", text)
    if match is None:
        return np.nan
    number = float(match.group(1).replace(",", "."))
    if "min" in text:
        return number / 60.0
    if "sem" in text or "week" in text:
        return number * 24.0 * 7.0
    if "dia" in text or "day" in text:
        return number * 24.0
    return number


def _empirical_family_mapping(config: dict[str, Any]) -> dict[str, str]:
    """Build the normalized drug-to-broad-family map from the YAML config."""
    settings = merged_csv_options(config)
    groups = settings.get("antibiotic_family_groups", {})
    aliases = settings.get("antibiotic_aliases", {})
    mapping: dict[str, str] = {}
    for entry in config.get("domain", {}).get("antimicrobial_groups", []):
        if len(entry) < 3:
            continue
        source_name, family, english = entry
        broad = groups.get(family, family)
        for name in (source_name, english):
            if name and str(name).lower() != "null":
                normalized = aliases.get(slug(name), slug(name))
                mapping[normalized] = broad
    for family, broad in groups.items():
        mapping[aliases.get(slug(family), slug(family))] = broad
    return mapping


def use_empirical_treatment_features(config: dict[str, Any]) -> bool:
    """Return the explicit YAML switch controlling empirical-treatment features."""
    value = config.get("use_tto_empirico")
    if value is None:
        value = config.get("features", {}).get("use_tto_empirico", False)
    if not isinstance(value, bool):
        raise ValueError("use_tto_empirico must be a YAML boolean (true or false)")
    return value


def _empirical_family_dummy_columns(config: dict[str, Any]) -> list[str]:
    """Return stable ML dummy columns for the configured empirical families."""
    settings = merged_csv_options(config)
    configured = settings.get("antibiotic_family_groups", {})
    families: list[str] = []
    for family in configured.values():
        family = str(family).strip()
        if family and family not in families:
            families.append(family)
    if "Otros_no_clasificados" not in families:
        families.append("Otros_no_clasificados")
    return [f"tto_empirico_{family}" for family in families]


EMPIRICAL_ROUTE_DUMMY_NAMES = [
    "oral",
    "intravenosa",
]


def _empirical_route(value: Any) -> str:
    """Normalize empirical administration routes to stable ML categories."""
    text = normalize_text(value)

    tokens = set(text.split())
    if tokens.intersection({"oral", "enteral", "po"}):
        return "oral"
    if any(token in text for token in ("intraven", "endoven", "parenter", "perf")) \
            or re.search(r"(^| )iv($| )", text):
        return "intravenosa"



def preprocess_empirical_treatment(
    tables: dict[str, pd.DataFrame],
    infection_result: PreprocessResult,
    metadata: dict[str, str],
    config: dict[str, Any],
) -> PreprocessResult:
    """Create one empirical-treatment feature row per selected episode.

    Only empirical treatments starting on t0, t+1 or t+2 relative to the
    episode's selected hemoculture are eligible. The first eligible treatment
    is retained, while the multi-treatment features summarize all eligible
    treatment rows for the episode.
    """
    selected = infection_result.df[ADMISSION_KEYS].drop_duplicates().copy()
    result = selected.copy()
    result["dias_tto_empirico"] = np.nan
    result["tto_empirico_yes_no"] = 0
    result["tto_empirico_antimicrobiano"] = pd.NA
    result["tto_empirico_multi_dosis"] = 0
    result["tto_empirico_multi_type"] = 0
    result["tto_empirico_multi_count"] = 0
    empirical_dummy_columns = _empirical_family_dummy_columns(config)
    for column in empirical_dummy_columns:
        result[column] = 0
    empirical_route_dummy_columns = [
        f"tto_empirico_via_{route}" for route in EMPIRICAL_ROUTE_DUMMY_NAMES
    ]
    for column in empirical_route_dummy_columns:
        result[column] = 0

    source = tables.get("tto_antimicrobiano")
    infection = tables.get("episodio_infeccion")
    if source is None or infection is None or source.empty or infection.empty:
        log = finalize_log(
            table_name="tto_antimicrobiano_empirico",
            input_df=source if source is not None else result,
            output_df=result,
            merge_keys=ADMISSION_KEYS,
        )
        attach_metadata(log, metadata)
        return validate_result(PreprocessResult(result, log))

    tx = clean_missing_values(source.copy())
    inf = clean_missing_values(infection.copy())
    inf["fecha_ingreso"] = pd.to_datetime(inf["fecha_ingreso"], errors="coerce")
    inf["fecha_cultivo"] = pd.to_datetime(inf["fecha_cultivo"], errors="coerce")
    links = inf.merge(
        selected,
        left_on=["record_id", "fecha_ingreso", "fecha_cultivo"],
        right_on=["record_id", "fecha_ingreso", "fecha_hemocultivo"],
        how="inner",
    )[["episode_id", *ADMISSION_KEYS]].drop_duplicates()
    if links.empty:
        log = finalize_log(table_name="tto_antimicrobiano_empirico", input_df=source, output_df=result, merge_keys=ADMISSION_KEYS)
        attach_metadata(log, metadata)
        return validate_result(PreprocessResult(result, log))

    tx = tx.merge(links, on="episode_id", how="inner")
    tx = tx.loc[tx["tipo_tratamiento"].astype("string").str.strip().str.casefold().eq("empirico")].copy()
    tx["fecha_inicio"] = pd.to_datetime(tx["fecha_inicio"], errors="coerce")
    tx["fecha_hemocultivo"] = pd.to_datetime(tx["fecha_hemocultivo"], errors="coerce")
    tx["day_offset"] = (
        tx["fecha_inicio"].dt.normalize() - tx["fecha_hemocultivo"].dt.normalize()
    ).dt.days
    tx = tx.loc[tx["day_offset"].between(0, 2, inclusive="both")].copy()
    if tx.empty:
        log = finalize_log(table_name="tto_antimicrobiano_empirico", input_df=source, output_df=result, merge_keys=ADMISSION_KEYS)
        attach_metadata(log, metadata)
        return validate_result(PreprocessResult(result, log))

    tx = tx.sort_values(
        [*ADMISSION_KEYS, "fecha_inicio", "numero_tratamiento"],
        kind="mergesort",
    )
    mapping = _empirical_family_mapping(config)
    aliases = merged_csv_options(config).get("antibiotic_aliases", {})
    atc_names = merged_csv_options(config).get("antibiotic_atc_names", {})

    def treatment_family(row: pd.Series) -> str:
        raw_name = str(row.get("antimicrobiano") or "")
        normalized_name = aliases.get(slug(raw_name), slug(raw_name))
        atc_name = atc_names.get(
            str(row.get("atc") or "").strip().upper(), normalized_name
        )
        return mapping.get(atc_name, "Otros_no_clasificados")

    tx["empirico_family"] = tx.apply(treatment_family, axis=1)
    tx["empirico_route"] = tx["via_administracion"].map(_empirical_route)
    tx["empirico_dose_key"] = (
        tx["dosis"].map(normalize_text).replace("", "<MISSING>")
    )

    for keys, group in tx.groupby(ADMISSION_KEYS, sort=False, dropna=False):
        first = group.iloc[0]
        index = result.index
        mask = pd.Series(True, index=index)
        for key, value in zip(ADMISSION_KEYS, keys if isinstance(keys, tuple) else (keys,)):
            mask &= result[key].eq(value)
        target_index = result.index[mask]
        if len(target_index) != 1:
            continue
        target = target_index[0]
        result.at[target, "dias_tto_empirico"] = int(first["day_offset"]) + 1
        result.at[target, "tto_empirico_yes_no"] = 1
        result.at[target, "tto_empirico_antimicrobiano"] = first["empirico_family"]
        for family in group["empirico_family"].dropna().unique():
            dummy_column = f"tto_empirico_{family}"
            if dummy_column in result.columns:
                result.at[target, dummy_column] = 1
        for route in group["empirico_route"].dropna().unique():
            route_column = f"tto_empirico_via_{route}"
            if route_column in result.columns:
                result.at[target, route_column] = 1
        result.at[target, "tto_empirico_multi_count"] = int(len(group))
        result.at[target, "tto_empirico_multi_type"] = int(
            group["empirico_family"].nunique(dropna=False) > 1
        )
        result.at[target, "tto_empirico_multi_dosis"] = int(
            group.groupby("empirico_family", dropna=False)["empirico_dose_key"]
            .nunique(dropna=False)
            .gt(1)
            .any()
        )

    log = finalize_log(table_name="tto_antimicrobiano_empirico", input_df=source, output_df=result, merge_keys=ADMISSION_KEYS)
    attach_metadata(log, metadata)
    add_change(
        log,
        "created_variables",
        source=list(source.columns),
        target=["dias_tto_empirico", "tto_empirico_yes_no", "tto_empirico_antimicrobiano", "tto_empirico_multi_dosis", "tto_empirico_multi_type", "tto_empirico_multi_count", *empirical_dummy_columns, *empirical_route_dummy_columns],
        how="select empirical treatments starting on t0/t+1/t+2; create multi-hot antimicrobial-family and administration-route indicators; summarize family multiplicity and eligible treatment count",
    )
    log.validation_checks.append(f"empirical_treatment_feature_rows:{int((result['tto_empirico_yes_no'] == 1).sum())}")
    return validate_result(PreprocessResult(result, log))


def merge_results(results: dict[str, PreprocessResult], metadata: dict[str, str], config: dict[str, Any]) -> PreprocessResult:
    base = normalize_merge_key_dtypes(results["episodio_ingreso"].df.copy())
    input_df = base.copy()
    for name, result in results.items():
        if name == "episodio_ingreso":
            continue
        right = normalize_merge_key_dtypes(result.df)
        merge_keys = ["record_id"] if result.log.merge_keys == ["record_id"] else ADMISSION_KEYS
        # ``centro`` is a shared source identifier present in several SQLite
        # tables, but it is not a feature. Keep the admission-table value once
        # instead of allowing pandas to create centro_x/centro_y collisions.
        duplicate_source_columns = [
            column for column in ("centro", "hospital", "hospital_cohort")
            if column in right.columns and column in base.columns and column not in merge_keys
        ]
        right = right.drop(columns=duplicate_source_columns, errors="ignore")
        if result.log.merge_keys == ["record_id"]:
            base = base.merge(right, on="record_id", how="left")
        else:
            base = base.merge(right, on=ADMISSION_KEYS, how="left")

    base["fecha_ingreso"] = pd.to_datetime(base["fecha_ingreso"], errors="coerce")
    if "fecha_nacimiento" in base.columns:
        base["age"] = ((base["fecha_ingreso"] - base["fecha_nacimiento"]).dt.days / 365.25).round(1)

    # Compatibility aliases used by the Excel-derived cohort table.
    aliases = {
        "age": "edad",
        "ALT": "alt",
        "AST": "ast",
        "LDH": "ldh",
        "IRAs_nosomial": "IRAs_nosocomial",
        "TPH": "tph",
        "TOS": "trasplante_organo_solido",
    }
    for source, target in aliases.items():
        if source in base.columns and target not in base.columns:
            base[target] = base[source]

    # For non-RS hospitals, an absent row is a true zero. For RS/HURS, retain
    # SQLite-derived history only when an earlier admission is available;
    # without a readmission, the unavailable previous-history table remains NaN.
    hospital_values = base.get("centro", pd.Series(pd.NA, index=base.index))
    non_rs = ~hospital_values.astype("string").str.strip().str.casefold().isin(["rs", "hurs"])
    prior_columns = [
        column for column in base.columns
        if column.startswith(("prev_antib_", "prev_infec_", "prev_resist_"))
    ]
    if prior_columns:
        base.loc[non_rs, prior_columns] = base.loc[non_rs, prior_columns].fillna(0.0)
        # RS/HURS did not provide the prior-treatment table. Even when a
        # previous readmission can be reconstructed from SQLite, prior
        # antibiotic fields are not reliably available in Hoja1 and must stay
        # missing rather than being inferred from treatment rows.
        hurs_antibiotic_columns = [
            column for column in prior_columns if column.startswith("prev_antib_")
        ]
        if hurs_antibiotic_columns:
            base.loc[~non_rs, hurs_antibiotic_columns] = np.nan
        hurs_previous_history_columns = [
            column for column in prior_columns
            if column.startswith(("prev_infec_", "prev_resist_"))
        ]
        hurs_without_readmission = (
            ~non_rs
            & ~base.get("previous_readmission", pd.Series(False, index=base.index)).fillna(False).astype(bool)
        )
        if hurs_previous_history_columns:
            base.loc[hurs_without_readmission, hurs_previous_history_columns] = np.nan

    base = base.drop(columns=["previous_readmission"], errors="ignore")

    # Shared CBC-derived indices and current hemoculture Gram-class flags.
    # This is done before configured drops so organism_list can support mixed
    # cultures while the final modelling table retains only numeric flags.
    base = add_derived_features(base, config)

    # Do not carry forward obsolete microorganism-count or last-organism
    # features from older SQLite exports.
    obsolete_history_columns = [
        column for column in base.columns
        if column.startswith(("last_prev_", "n_microorganismos", "n_microorgnaimso"))
    ]
    base = base.drop(columns=obsolete_history_columns, errors="ignore")
    if "hipotermia_hipertermia" not in base.columns:
        temperature_flags = [
            column for column in ("hipotermia", "hipertermia") if column in base.columns
        ]
        if temperature_flags:
            base["hipotermia_hipertermia"] = base[temperature_flags].max(axis=1)
    # ``centro`` is the canonical hospital identifier. Do not create a second
    # ``hospital`` alias in the exported table.
    if "hospit_mes_previo" in base.columns and "prev_hospit_30d" not in base.columns:
        base["prev_hospit_30d"] = pd.to_numeric(base["hospit_mes_previo"], errors="coerce")
    if "carga_dispositivos" not in base.columns:
        device_columns = [
            column for column in [
                "cateter_venoso", "sonda_urinaria", "sonda_nasogastrica",
                "derivacion_ventriculoper", "valvula_prot_cardiaca",
                "portador_otros_disposit",
            ] if column in base.columns
        ]
        if device_columns:
            base["carga_dispositivos"] = base[device_columns].apply(
                pd.to_numeric, errors="coerce"
            ).sum(axis=1, min_count=len(device_columns))
    focus_aliases = {
        "foco__urinario": ("urinaria", "urinario", "via_urinaria"),
        "foco__biliar": ("biliares", "biliar"),
        "foco__intraabdominal": ("intraabdominal",),
        "foco__cateter_venoso": ("cateter_vascular", "cateter_venoso"),
        "foco__pulmonar": ("respiratorio_inferior", "pulmonar"),
    }
    for target, tokens in focus_aliases.items():
        matching = [
            column for column in base.columns
            if column.startswith("foco_") and any(token in column.casefold() for token in tokens)
        ]
        if matching:
            base[target] = base[matching].max(axis=1)
    if "foco_desconocido" not in base.columns and "foco_fiebre_sin_foco" in base.columns:
        base["foco_desconocido"] = base["foco_fiebre_sin_foco"]
    if "foco_other" not in base.columns:
        known_focus = [column for column in focus_aliases if column in base.columns]
        if known_focus:
            unknown_focus = base.get("foco_desconocido", pd.Series(0, index=base.index))
            base["foco_other"] = (
                base[known_focus].max(axis=1).eq(0)
                & unknown_focus.fillna(0).eq(0)
            ).astype(float)

    # Match the Excel-derived admission-area indicators.
    if "area_hosp" in base.columns:
        area = base["area_hosp"].map(lambda value: slug(value) if pd.notna(value) else "")
        for source, output in {
            "uci": "uci_admission",
            "general": "general_admission",
            "urgencias": "urgencias_admission",
        }.items():
            base[output] = area.eq(source).astype(float).where(area.ne(""))
        base = nullify_configured_admission_area_indicators(base, config)

    # Fill count-like variables created before the selected hemoculture.
    count_defaults = [
        column
        for column in base.columns
        if column.endswith("_count") or column.endswith("_rows") or column.endswith("_n_rows")
    ]
    base[count_defaults] = base[count_defaults].fillna(0)
    for column in ["has_uci_record"]:
        if column in base.columns:
            base[column] = base[column].fillna(0)
    for column in [
        "resistance_mechanism_target",
        "fenotipo_resistencia",
    ]:
        if column in base.columns:
            base[column] = base[column].fillna("NEGATIVE")
    for column in [
        "organism_list",
        "resistance_mechanism_labels",
    ]:
        if column in base.columns:
            base[column] = base[column].fillna("[]")

    # Keep the complete merged dataframe here.  Filtering is deliberately
    # deferred to export_dataset_outputs so the unsuffixed CSV remains a full
    # audit/research trace containing helper, source, recoded and derived fields.
    filtered_columns = config_drop_columns(config, base.columns.tolist())

    duplicate_selected_admissions = duplicate_key_groups(base, BASE_ADMISSION_KEYS)
    if duplicate_selected_admissions:
        raise ValueError(
            "Final dataset is not one row per record_id + fecha_ingreso after hemoculture selection: "
            f"{duplicate_selected_admissions} duplicated admission groups."
        )

    log = finalize_log(
        table_name="merged_dataset",
        input_df=input_df,
        output_df=base,
        merge_keys=ADMISSION_KEYS,
    )
    attach_metadata(log, metadata)
    add_change(
        log,
        "created_variables",
        source=["fecha_ingreso", "fecha_nacimiento"],
        target="age",
        how="calculate patient age at admission date only; no age_at_hemoculture variable is created",
    )
    add_change(
        log,
        "dropped_variables",
        source=filtered_columns,
        target=base.columns.tolist(),
        how="columns scheduled for removal only from the _filtered modelling export; retained in the complete unsuffixed audit export",
    )
    add_change(
        log,
        "transformed_variables",
        source=list(results.keys()),
        target=base.columns.tolist(),
        how=(
            "left-join all episode-level tables to selected episodio_ingreso base; "
            "final base contains one selected hemoculture per admission"
        ),
    )
    log.validation_checks.append(f"duplicate_selected_admissions:{duplicate_selected_admissions}")
    append_target_validation_checks(log, base, config)
    return validate_result(PreprocessResult(df=base, log=log))


def export_dataset_outputs(
    df: pd.DataFrame, output_path: Path, config: dict[str, Any]
) -> tuple[pd.DataFrame, list[str], Path]:
    # The unsuffixed CSV is the complete audit/research export. Filtering is
    # applied only to the modelling copy ending in ``_filtered.csv``.
    serializable = df.copy()
    # Legacy elapsed-to-death fields are outcomes, never model predictors.
    obsolete = serializable.filter(regex=r"^mortalidad_(?:(?:14|30)_)?dias_desde_.+$").columns.tolist()
    config_drops = (
        config_drop_columns(config, serializable.columns.tolist())
        + obsolete
    )
    append_target_validation_checks(
        TableLog(
            table_name="_export_validation",
            input_rows=len(df),
            output_rows=len(serializable),
            input_columns=df.columns.tolist(),
            output_columns=serializable.columns.tolist(),
            merge_keys=[],
        ),
        serializable,
        config,
    )
    for column in serializable.select_dtypes(include=["datetime64[ns]"]).columns:
        serializable[column] = serializable[column].dt.strftime("%Y-%m-%d")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable.to_csv(output_path, index=False)
    # Clinical-rule columns are audit helpers used to build infec_* features;
    # keep them in the full export but exclude them from the modelling table.
    helper_columns = [
        "microorganismo_clinical_rule_status",
        "microorganismo_combination_key",
        "microorganismo_group",
    ]
    filtered = serializable.drop(columns=config_drops + helper_columns, errors="ignore")
    config_drops.extend(column for column in helper_columns if column in serializable.columns)
    filtered_path = output_path.with_name(f"{output_path.stem}_filtered.csv")
    filtered.to_csv(filtered_path, index=False)
    export_admission_stratified_outputs(
        serializable=serializable,
        filtered=filtered,
        output_path=output_path,
        config=config,
    )
    return filtered, sorted(set(config_drops)), filtered_path


def export_admission_stratified_outputs(
    *,
    serializable: pd.DataFrame,
    filtered: pd.DataFrame,
    output_path: Path,
    config: dict[str, Any],
) -> dict[str, Path]:
    """Export one filtered modelling CSV for each configured admission area.

    The area is evaluated on the complete export because ``area_hosp`` is an
    administrative field and is intentionally removed from the normal filtered
    modelling table.  Empty strata are still written with the full filtered
    header so downstream jobs have a stable file contract.
    """
    options = config.get("stratify_admission", {}) or {}
    if not options.get("enabled", False):
        return {}

    area_column = str(options.get("column", "area_hosp"))
    if area_column not in serializable.columns:
        return {}

    categories = options.get("categories", {}) or {}
    if not isinstance(categories, dict) or not categories:
        raise ValueError("stratify_admission.categories must be a non-empty mapping")

    normalized_area = serializable[area_column].map(
        lambda value: slug(value) if pd.notna(value) else ""
    )
    paths: dict[str, Path] = {}
    for label, configured_values in categories.items():
        output_label = slug(label)
        if not output_label:
            raise ValueError(f"Invalid admission-stratification label: {label!r}")
        if isinstance(configured_values, str):
            configured_values = [configured_values]
        if not isinstance(configured_values, (list, tuple, set)) or not configured_values:
            raise ValueError(
                f"stratify_admission category {label!r} must contain one or more values"
            )
        accepted = {slug(value) for value in configured_values if slug(value)}
        if not accepted:
            raise ValueError(
                f"stratify_admission category {label!r} has no usable values"
            )
        mask = normalized_area.isin(accepted)
        stratified_path = output_path.with_name(
            f"{output_path.stem}_{output_label}_filtered.csv"
        )
        filtered.loc[mask].to_csv(stratified_path, index=False)
        paths[output_label] = stratified_path
    return paths


def build_run_log(
    input_path: Path,
    output_path: Path,
    config_path: Path,
    metadata: dict[str, str],
) -> TableLog:
    log = TableLog(
        table_name="_pipeline_run",
        input_rows=0,
        output_rows=0,
        input_columns=[],
        output_columns=[],
        merge_keys=[],
    )
    attach_metadata(log, metadata)
    log.notes.extend(
        [
            f"input_file_path={input_path}",
            f"output_file_path={output_path}",
            f"config_path={config_path}",
            "aggregation_level=one selected fecha_hemocultivo per record_id + fecha_ingreso",
            "antimicrobial_treatment_exposure=excluded_to_avoid_post_hemoculture_leakage",
            "filtering_config=preprocess_bacthecom.yml",
        ]
    )
    return log


def build_filtered_dataset_log(
    full_df: pd.DataFrame,
    filtered_df: pd.DataFrame,
    dropped_columns: list[str],
    output_path: Path,
    filtered_path: Path,
    config_path: Path,
    metadata: dict[str, str],
) -> TableLog:
    log = finalize_log(
        table_name="filtered_dataset",
        input_df=full_df,
        output_df=filtered_df,
        merge_keys=[key for key in ADMISSION_KEYS if key in filtered_df.columns],
    )
    attach_metadata(log, metadata)
    add_change(
        log,
        "dropped_variables",
        source=dropped_columns,
        target=filtered_df.columns.tolist(),
        how=f"drop columns matching explicit names or glob patterns from {config_path}",
    )
    log.notes.extend([f"full_output_path={output_path}", f"filtered_output_path={filtered_path}"])
    log.validation_checks.append(f"filtered_columns_dropped:{len(dropped_columns)}")
    return log


def run_pipeline(
    input_path: Path = DEFAULT_DB_PATH,
    output_path: Path = DEFAULT_OUTPUT_PATH,
    config_path: Path = DEFAULT_CONFIG_PATH,
    run_label: str = "",
    hospital: str | None = None,
) -> PipelineArtifacts:
    config = load_config(config_path)
    metadata = run_metadata(run_label)
    metadata["config_name"] = str(config.get("metadata", {}).get("config_name", metadata.get("config_name", "")))
    metadata["config_version"] = str(config.get("metadata", {}).get("config_version", metadata.get("config_version", "")))
    metadata["config_path"] = str(config_path)
    if input_path.suffix.lower() == ".csv":
        from preprocess_merged_csv import preprocess_csv

        raw, full, filtered, audit = preprocess_csv(input_path, output_path, config, config_path, hospital=hospital)

        logs = []
        for name, source, result in [("merged_dataset", raw, full), ("filtered_dataset", full, filtered)]:
            log = finalize_log(table_name=name, input_df=source, output_df=result, merge_keys=[])
            attach_metadata(log, metadata)
            log.metadata["csv_audit"] = audit
            for correction in audit.get("hospital_specific_laboratory_corrections", {}).get("rules", []):
                log.notes.append(
                    "laboratory_correction: "
                    f"{correction['hospital']}/{correction['column']} "
                    f"{correction['operation']} {correction['value']} "
                    f"changed_rows={correction['changed_rows']}"
                )
            add_change(log, "transformed_variables", source=source.columns.tolist(), target=result.columns.tolist(),
                       how="Merged CSV: normalize missing/numeric values, derive mortality targets, encode categories, prior organism/resistance summaries, pooled antibiotic history, clinical indicators, and explicit predictor/outcome separation; previous infection focus is not inferred from specimen; see audit and schema JSON files")
            append_target_validation_checks(log, result, config)
            logs.append(log)
        export_logs(logs, summary_output_path=output_path.with_name(f"{output_path.stem}_log_summary.csv"),
                    detailed_output_path=output_path.with_name(f"{output_path.stem}_log_detailed.json"))
        return PipelineArtifacts(tables={"final": full, "filtered": filtered}, logs=logs)
    if hospital is not None:
        raise ValueError("hospital selection requires merged CSV input")
    tables = load_tables(input_path)
    metadata["excel_fallbacks"] = {
        "huvh_charlson": restore_huvh_charlson_from_workbook(tables, config)
    }
    hospital_selection_audit = {"requested_scope": "cohort", "policy": "No hospital scope was selected."}
    if hospital is not None:
        tables, hospital_selection_audit = filter_tables_by_hospital_selection(tables, hospital)
    # An explicit hospital scope is already an inclusion filter.  Do not apply
    # the cohort-level exclusion list afterwards (notably, ``sc`` maps to HUSC
    # and would otherwise be filtered back out immediately).
    if hospital is not None:
        hospital_filter_audit = {
            "enabled": False,
            "excluded_values": [],
            "excluded_rows_by_table": {},
            "policy": "Cohort hospital exclusions skipped because an explicit hospital scope was selected.",
        }
    else:
        tables, hospital_filter_audit = filter_tables_by_hospital(tables, config)
    metadata["hospital_filter"] = hospital_filter_audit
    metadata["hospital_selection"] = hospital_selection_audit
    results: dict[str, PreprocessResult] = {}
    results["episodio_ingreso"] = preprocess_episodio_ingreso(tables, metadata, config)
    results["paciente"] = preprocess_paciente(tables, metadata)
    results["comorbilidad"] = preprocess_comorbilidad(tables, metadata)
    results["factores_riesgo_infeccion_bmr"] = preprocess_simple_admission_table(
        tables,
        "factores_riesgo_infeccion_bmr",
        metadata,
        binary_columns=[
            "hospit_ano_previo",
            "hospit_mes_previo",
            "hospit_ano_previo_uci",
            "cirugia_previa_sin_implante",
            "cirugia_previa_con_implante",
            "asistencia_sanitaria_prev",
            "hemodialisis_permanente",
            "dialisis_peritoneal",
            "cateter_venoso",
            "sonda_urinaria",
            "sonda_nasogastrica",
            "derivacion_ventriculoper",
            "valvula_prot_cardiaca",
            "portador_otros_disposit",
        ],
    )
    results["signos_sintomas"] = preprocess_signos_sintomas(tables, metadata, config)
    results["laboratorio"] = preprocess_laboratorio(tables, metadata, config)
    results["episodio_uci"] = preprocess_episodio_uci(tables, metadata)
    results["episodio_infeccion"] = preprocess_episodio_infeccion(tables, metadata, config)
    results["tto_antimicrobiano"] = preprocess_antibiotics(
        tables, results["episodio_infeccion"], metadata, config
    )
    if use_empirical_treatment_features(config):
        results["tto_antimicrobiano_empirico"] = preprocess_empirical_treatment(
            tables, results["episodio_infeccion"], metadata, config
        )
    else:
        metadata["tto_empirico"] = "disabled_by_config_use_tto_empirico_false"
    # Do not include antibiogram-derived features or cefalosporin-resistance targets
    # for this mortality model. They are post-culture microbiology outputs and can
    # introduce leakage or answer a different prediction task.
    # Do not include antimicrobial treatment exposures outside the explicitly
    # selected empirical t0-t+2 features: later antibiotics are post-index
    # information and can leak outcome/severity.
    merged = merge_results(results, metadata, config)

    filtered_df, dropped_columns, filtered_path = export_dataset_outputs(
        merged.df,
        output_path,
        config,
    )
    logs = [
        build_run_log(input_path, output_path, config_path, metadata),
        *[result.log for result in results.values()],
        merged.log,
        build_filtered_dataset_log(
            merged.df,
            filtered_df,
            dropped_columns,
            output_path,
            filtered_path,
            config_path,
            metadata,
        ),
    ]
    export_logs(
        logs,
        summary_output_path=output_path.with_name(f"{output_path.stem}_log_summary.csv"),
        detailed_output_path=output_path.with_name(f"{output_path.stem}_log_detailed.json"),
    )
    return PipelineArtifacts(
        tables={name: result.df for name, result in results.items()}
        | {"final": merged.df, "filtered": filtered_df},
        logs=logs,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Preprocess BAcTHECOM SQLite or merged CSV data into a mortality modelling dataset."
    )
    parser.add_argument("--input-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--output-path", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--config-path", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--run-label", default="")
    parser.add_argument("--hospital", choices=["vr", "rs", "ryc", "vh", "sc"],
                        help="Process only this hospital from CSV or integrated SQLite input; default: full cohort")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_pipeline(
        input_path=args.input_path,
        output_path=args.output_path,
        config_path=args.config_path,
        run_label=args.run_label,
        hospital=args.hospital,
    )


if __name__ == "__main__":
    main()
