"""Source-neutral feature and target transformations.

This module contains rules that operate on a pandas frame, regardless of
whether the frame came from the normalized SQLite database or an Excel/CSV
cohort export.  Source-specific loading, joins, and audit writing belong in
``preprocess_pipeline`` and ``preprocess_merged_csv`` respectively.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

import numpy as np
import pandas as pd


def slug(value: Any) -> str:
    """Return the project-wide accent-insensitive token representation."""
    value = unicodedata.normalize("NFKD", str(value).lower())
    value = "".join(character for character in value if not unicodedata.combining(character))
    value = value.replace("l·l", "l").replace("l.l", "l")
    return re.sub(r"[^a-z0-9]+", "_", value).strip("_")


def parse_date(values: pd.Series) -> pd.Series:
    """Parse ISO-like dates without raising on source-specific bad values."""
    return pd.to_datetime(values, format="ISO8601", errors="coerce")


def consciousness_flag(values: pd.Series) -> pd.Series:
    """Encode documented altered-consciousness values as 0/1."""
    text = values.fillna("").map(slug)
    positive = text.str.contains(r"(?:^|_)(?:somnol|estupor|coma(?:toso)?(?:_|$))", regex=True)
    negative = text.str.contains(r"^(?:no|sin)(?:_|$)", regex=True)
    return ((positive & ~negative) | text.isin(["1", "1_0", "si", "yes", "true"])).astype(int)


def resolve_polymicrobial_episodes(organisms: pd.Series, options: dict[str, Any]):
    """Apply configured organism combinations independently of source format."""
    rules = options.get("clinical_polymicrobial_resolution", {})
    enabled = rules.get("enabled", False)
    if enabled and (rules.get("scope") != "current_hemoculture"
                    or rules.get("unmatched_policy") != "preserve_and_audit"):
        raise ValueError("Unsupported clinical polymicrobial resolution scope/policy")
    aliases = rules.get("organism_aliases", {})
    suffix = rules.get("annotation_suffix_pattern")

    def signature(value):
        parts = []
        for part in re.split(r"[;,|+]+", str(value)):
            name = slug(part)
            if suffix:
                name = re.sub(suffix, "", name)
            name = aliases.get(name, name)
            if name:
                parts.append(name)
        return tuple(sorted(set(parts)))

    lookup = {}
    for combination, label in rules.get("combinations", {}).items():
        key = signature(combination)
        if len(key) < 2 or key in lookup:
            raise ValueError(f"Invalid or duplicate clinical organism combination: {combination}")
        lookup[key] = label

    valid_keys = set()
    for value in options.get("valid_microorganisms", []) or []:
        key = slug(value)
        if suffix:
            key = re.sub(suffix, "", key)
        if key:
            valid_keys.add(key)

    resolved, statuses, signatures = [], [], []
    invalid_values = {}
    for value in organisms:
        key = signature(value) if pd.notna(value) else ()
        invalid_parts = sorted(part for part in key if valid_keys and part not in valid_keys)
        if invalid_parts:
            invalid_values.setdefault(str(value), set()).update(invalid_parts)
        if not enabled:
            result, status = value, "disabled"
        elif not key:
            result, status = value, "missing"
        elif len(key) < 2:
            result, status = value, "single_taxon"
        elif key in lookup:
            result, status = lookup[key], "matched"
        else:
            # Preserve the raw composite for multihot feature extraction. The
            # audit status still records that no adjudicated combination matched.
            result, status = value, "unlisted_combination"
        resolved.append(result)
        statuses.append(status)
        signatures.append(" + ".join(key))

    result = pd.DataFrame({
        "microorganismo_recoded": resolved,
        "microorganismo_clinical_rule_status": statuses,
        "microorganismo_combination_key": signatures,
    }, index=organisms.index)
    unmatched = organisms[result.microorganismo_clinical_rule_status.eq("unlisted_combination")]
    audit = {
        "enabled": enabled,
        "source_file": rules.get("source_file"),
        "source_sheet": rules.get("source_sheet"),
        "source_sha256": rules.get("source_sha256"),
        "configured_combinations": len(lookup),
        "status_counts": result.microorganismo_clinical_rule_status.value_counts().to_dict(),
        "resolved_label_counts": result.loc[
            result.microorganismo_clinical_rule_status.eq("matched"),
            "microorganismo_recoded",
        ].value_counts().to_dict(),
        "unlisted_combinations": unmatched.value_counts().to_dict(),
        "valid_microorganism_source": options.get("valid_microorganisms_source"),
        "valid_microorganism_source_column": options.get("valid_microorganisms_source_column"),
        "valid_microorganism_count": len(valid_keys),
        "unrecognized_microorganisms": {
            value: sorted(parts) for value, parts in invalid_values.items()
        },
        "policy": (
            "Exact clinical mappings for current organism features are applied first; "
            "every other current episode containing at least two organisms is coded as "
            "polimicrobiano. Raw organisms and resistance annotations remain in the audit."
        ),
    }
    return result, audit


HEPATOPATHY_SOURCE_COLUMNS = ("hepatopatia_ligera", "hepatopatia_moderada_o_grave")


def hepatopathy_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive liver-disease indicators with the documented missingness rule."""
    result = pd.DataFrame(index=frame.index)
    for column in HEPATOPATHY_SOURCE_COLUMNS:
        values = frame.get(column, pd.Series(np.nan, index=frame.index))
        values = values.astype("string").str.strip().str.lower().replace(
            {"si": "1", "sí": "1", "yes": "1", "true": "1", "no": "0", "false": "0"}
        )
        result[column] = pd.to_numeric(values, errors="coerce").fillna(0).astype(float)
    result["hepatopatia_yes_no"] = result.eq(1).any(axis=1).astype(float)
    return result


def mortality_values(values: pd.Series) -> pd.Series:
    """Normalize mortality flags without silently imputing unknown values."""
    normalized = values.astype("string").str.strip().str.lower()
    normalized = normalized.mask(normalized.eq(""))
    normalized = normalized.replace({"false": "0", "true": "1"})
    numeric = pd.to_numeric(normalized, errors="coerce").astype(float)
    invalid = normalized.notna() & (numeric.isna() | ~numeric.isin([0, 1]))
    if invalid.any():
        unexpected = sorted(normalized[invalid].unique().tolist())
        raise ValueError(
            "mortalidad must contain 0, 1, False, True, or missing values; "
            f"unexpected values: {unexpected}"
        )
    return numeric


def mortality_targets(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    """Create admission-referenced mortality targets for either input source."""
    required = {"mortalidad", "fecha_mortalidad", "fecha_ingreso"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Mortality targets require columns: {sorted(missing)}")
    raw = mortality_values(frame["mortalidad"])
    death = parse_date(frame["fecha_mortalidad"])
    targets = pd.DataFrame(index=frame.index)
    targets["mortalidad_any"] = raw.mask(death.notna(), 1)
    settings = config.get("targets", {}).get("early_mortality", {})
    columns = settings.get("columns", {})
    days_from_admission = (death - parse_date(frame["fecha_ingreso"])).dt.days
    for window in settings.get("windows_days", [14, 30]):
        if int(window) == 7:
            continue
        name = columns.get(f"admission_{window}", f"mortalidad_{window}_dias")
        values = pd.Series(np.nan, index=frame.index)
        values.loc[targets.mortalidad_any.eq(0)] = 0
        known = targets.mortalidad_any.eq(1) & days_from_admission.ge(0)
        values.loc[known] = days_from_admission.loc[known].le(window).astype(int)
        targets[name] = values
    return targets


def episode_duration_targets(frame: pd.DataFrame) -> pd.DataFrame:
    """Derive episode durations using death, otherwise discharge, as endpoint.

    Durations are unknown when no endpoint exists or when the endpoint precedes
    admission. The supplied hospital duration is retained only for valid
    episodes, preventing impossible source values from becoming targets.
    """
    result = pd.DataFrame(index=frame.index)
    for column in ("fecha_ingreso", "fecha_hemocultivo", "fecha_alta", "fecha_mortalidad"):
        if column not in frame:
            frame = frame.assign(**{column: pd.NaT})
    admission = parse_date(frame["fecha_ingreso"])
    culture = parse_date(frame["fecha_hemocultivo"])
    endpoint = parse_date(frame["fecha_mortalidad"]).combine_first(parse_date(frame["fecha_alta"]))
    valid_endpoint = endpoint.notna() & admission.notna() & endpoint.ge(admission)
    result["duracion_episodio_ingreso"] = (endpoint - admission).dt.days.where(valid_endpoint).astype(float)
    valid_culture = valid_endpoint & culture.notna() & endpoint.ge(culture)
    result["duracion_episodio_hemocultivo"] = (endpoint - culture).dt.days.where(valid_culture).astype(float)
    supplied = pd.to_numeric(
        frame.get("duracion_hospitalizacion", pd.Series(np.nan, index=frame.index)),
        errors="coerce",
    )
    result["duracion_hospitalizacion"] = supplied.where(valid_endpoint).astype(float)
    return result


def create_hospitalization_duration_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Create cumulative prolonged-stay indicators from hospital duration."""
    result = frame.copy()
    if "duracion_hospitalizacion" not in result.columns:
        return result
    duration = pd.to_numeric(result["duracion_hospitalizacion"], errors="coerce")
    for days, name in ((7, "estancia_prolongada_7d"), (14, "estancia_prolongada_14d"), (30, "estancia_prolongada_30d")):
        result[name] = duration.ge(days).where(duration.notna(), pd.NA).astype("Int64")
    return result
