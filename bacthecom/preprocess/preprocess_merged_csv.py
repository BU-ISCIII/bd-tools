from __future__ import annotations

import fnmatch
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

# Also support the preprocessing launchers that import this file by local path.
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from bacthecom.episode_identity import add_episode_id

# Public compatibility import: the target is source-neutral and is also used
# by the SQLite pipeline. Existing CSV/Excel callers may continue importing it
# from this legacy module while the implementation lives in preprocess_features.
from bacthecom.preprocess import preprocess_features as _neutral_features
from bacthecom.preprocess.preprocess_features import episode_duration_targets


def slug(value: Any) -> str:
    value = unicodedata.normalize("NFKD", str(value).lower())
    value = "".join(character for character in value if not unicodedata.combining(character))
    value = value.replace("l·l", "l").replace("l.l", "l")
    return re.sub(r"[^a-z0-9]+", "_", value).strip("_")


def exclude_study_records(frame: pd.DataFrame, settings: dict):
    """Exclude configured hospital/record pairs before any episode processing."""
    excluded = pd.Series(False, index=frame.index)
    records = []
    hospital_column = "hospital" if "hospital" in frame else "hospital_cohort"
    for rule in settings.get("record_exclusions", []):
        if hospital_column not in frame or "record_id" not in frame:
            raise ValueError("Record exclusions require hospital and record_id columns")
        ids = frame.record_id.astype(str).str.strip().str.replace(r"\.0+$", "", regex=True)
        requested_id = re.sub(r"\.0+$", "", str(rule["record_id"]).strip())
        match = (frame[hospital_column].astype(str).str.strip().str.casefold().eq(str(rule["hospital"]).casefold())
                 & ids.eq(requested_id))
        for idx in frame.index[match & ~excluded]:
            records.append({"source_row_number": int(idx), "hospital": frame.at[idx, hospital_column],
                            "record_id": frame.at[idx, "record_id"],
                            "microorganismo": frame.at[idx, "microorganismo"] if "microorganismo" in frame else None,
                            "reason": rule["reason"]})
        excluded |= match
    return excluded, {"excluded_rows": int(excluded.sum()), "records": records,
                      "policy": "Hospital/record exclusions applied to pooled input before hospital selection and feature engineering."}


def exclude_configured_hospitals(frame: pd.DataFrame, config: dict[str, Any]):
    """Exclude configured hospital values before CSV feature engineering."""
    options = config.get("hospital_filter", {}) or {}
    column = next((candidate for candidate in ("centro", "hospital", "hospital_cohort") if candidate in frame.columns), None)
    excluded_values = {str(value).strip().casefold() for value in options.get("exclude", []) if str(value).strip()}
    if not options.get("enabled", False) or not excluded_values or column is None:
        return pd.Series(False, index=frame.index), {
            "enabled": bool(options.get("enabled", False)),
            "excluded_values": sorted(excluded_values),
            "excluded_rows": 0,
            "column": column,
            "policy": "No configured hospital exclusion was applied to the merged CSV.",
        }
    values = frame[column].astype("string").str.strip().str.casefold()
    excluded = values.isin(excluded_values)
    return excluded, {
        "enabled": True,
        "excluded_values": sorted(excluded_values),
        "excluded_rows": int(excluded.sum()),
        "column": column,
        "excluded_values_observed": sorted(values[excluded].dropna().unique().tolist()),
        "policy": "Configured hospital values were excluded before hospital selection and feature engineering.",
    }


def exclude_invalid_microorganisms(frame: pd.DataFrame, settings: dict):
    """Keep missing cultures, but remove recorded organisms outside the valid list."""
    options = settings.get("microbiology", {})
    column = "microorganismo"
    if column not in frame or not options.get("valid_microorganisms"):
        return pd.Series(False, index=frame.index), {
            "excluded_rows": 0,
            "unrecognized_values": {},
            "policy": "Valid microorganism filtering was not configured or the source column was absent.",
        }

    suffix = options.get("clinical_polymicrobial_resolution", {}).get("annotation_suffix_pattern")
    aliases = options.get("microbiology_aliases", {})
    valid = set()
    for value in options["valid_microorganisms"]:
        key = slug(value)
        key = {"e_coli": "escherichia_coli", "acinetobacter_baumanii": "acinetobacter_baumannii"}.get(key, key)
        if suffix:
            key = re.sub(suffix, "", key)
        valid.add(aliases.get(key, key))

    excluded = pd.Series(False, index=frame.index)
    unrecognized = {}
    for idx, value in frame[column].items():
        if pd.isna(value) or not str(value).strip():
            continue
        parts = [slug(part) for part in re.split(r"[;,|+]+", str(value)) if slug(part)]
        normalized = []
        for part in parts:
            if suffix:
                part = re.sub(suffix, "", part)
            part = {"e_coli": "escherichia_coli", "acinetobacter_baumanii": "acinetobacter_baumannii"}.get(part, part)
            normalized.append(aliases.get(part, part))
        invalid = sorted(set(part for part in normalized if part not in valid))
        if invalid:
            excluded.at[idx] = True
            unrecognized[str(value)] = invalid

    return excluded, {
        "excluded_rows": int(excluded.sum()),
        "unrecognized_values": unrecognized,
        "valid_microorganism_count": len(valid),
        "source": options.get("valid_microorganisms_source"),
        "source_column": options.get("valid_microorganisms_source_column"),
        "policy": "Rows with a recorded microorganism are retained only when every organism component matches the configured valid vocabulary; missing microorganism values are retained for negative/undetermined cultures.",
    }


def resolve_polymicrobial_episodes(organisms: pd.Series, options: dict):
    """Apply explicit workbook combinations, independent of organism order."""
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
    valid_values = options.get("valid_microorganisms", []) or []
    valid_keys = set()
    for value in valid_values:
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
            raw_value = str(value)
            invalid_values.setdefault(raw_value, set()).update(invalid_parts)
        if not enabled:
            result, status = value, "disabled"
        elif not key:
            result, status = value, "missing"
        elif len(key) < 2:
            result, status = value, "single_taxon"
        elif key in lookup:
            result, status = lookup[key], "matched"
        elif len(key) >= 2:
            # The workbook contains adjudicated exceptions. Any other current
            # episode with multiple organisms is still polymicrobial; it must
            # not survive as a composite categorical text value.
            result, status = "polimicrobiano", "fallback_polymicrobial"
        else:
            result, status = value, "unlisted_combination"
        resolved.append(result)
        statuses.append(status)
        signatures.append(" + ".join(key))
    result = pd.DataFrame({"microorganismo_recoded": resolved,
                           "microorganismo_clinical_rule_status": statuses,
                           "microorganismo_combination_key": signatures}, index=organisms.index)
    unmatched = organisms[result.microorganismo_clinical_rule_status.eq("unlisted_combination")]
    audit = {"enabled": enabled, "source_file": rules.get("source_file"),
             "source_sheet": rules.get("source_sheet"), "source_sha256": rules.get("source_sha256"),
             "configured_combinations": len(lookup),
             "status_counts": result.microorganismo_clinical_rule_status.value_counts().to_dict(),
             "resolved_label_counts": result.loc[result.microorganismo_clinical_rule_status.eq("matched"),
                                                  "microorganismo_recoded"].value_counts().to_dict(),
             "unlisted_combinations": unmatched.value_counts().to_dict(),
             "valid_microorganism_source": options.get("valid_microorganisms_source"),
             "valid_microorganism_source_column": options.get("valid_microorganisms_source_column"),
             "valid_microorganism_count": len(valid_keys),
             "unrecognized_microorganisms": {
                 value: sorted(parts) for value, parts in invalid_values.items()
             },
             "policy": "Exact clinical mappings for current organism features are applied first; every other current episode containing at least two organisms is coded as polimicrobiano. Raw organisms and resistance annotations remain in the audit."}
    return result, audit


def consciousness_flag(values: pd.Series) -> pd.Series:
    """Documented altered consciousness=1; normal/absent/missing=0 (owner rule)."""
    text = values.fillna("").map(slug)
    positive = text.str.contains(r"(?:^|_)(?:somnol|estupor|coma(?:toso)?(?:_|$))", regex=True)
    negative = text.str.contains(r"^(?:no|sin)(?:_|$)", regex=True)
    return ((positive & ~negative) | text.isin(["1", "1_0", "si", "yes", "true"])).astype(int)


def is_repeated_source(column: str) -> bool:
    """Match history/result slots without dropping names such as barthel_inf_90."""
    return bool(re.match(
        r"^(?:microbiology_prev_source_sheet|microbiology_prev_source_rows|microorganism_episodio_previo|feno_resist_infec_prev|especimen_previo|cultivo_previo|"
        r"area_hosp_infecc_previa|fecha_episodio_previo|resultado_antibiograma_infec_previa_[rsi](?:_cmi)?|"
        r"antimicrobiano_previo|atc_antib_prev|dias_trat_antimicrobiano|via_administ_antib_prev|"
        r"fecha_(?:inicio|fin)_antib_previo|microorganismo_otros_cult|fenotipo_resistencia_otros|"
        r"especimen_otros|area_hosp_otros|id_otros_cultivos|resultado_antibiograma_otros_[rsi](?:_cmi)?)_\d+$", column))


def parse_date(values: pd.Series) -> pd.Series:
    return pd.to_datetime(values, format="ISO8601", errors="coerce")


def load_domain_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    if config is not None and "domain" in config:
        return config["domain"]
    # Older run snapshots predate the consolidated domain section.
    path = Path(__file__).resolve().parent / "config/preprocess_bacthecom.yml"
    domain = yaml.safe_load(path.read_text())["domain"]
    domain.setdefault("child_pugh_levels", ["a", "b", "c"])
    return domain


def recency_features(days, has_history, uncertain_dates, prefix, windows):
    """Preserve uncertain recency in the window features themselves.

    Positive dated evidence wins; an undated record prevents a confident negative
    window flag. Days remain missing when no valid date exists, never fake zero.
    """
    result = pd.DataFrame(index=days.index)
    unknown = has_history & (days.isna() | uncertain_dates)
    for window in windows:
        if not isinstance(window, int) or window <= 0:
            raise ValueError("History windows must be positive integer days")
        positive = has_history & days.between(1, window)
        values = pd.Series(0.0, index=days.index).where(has_history)
        values.loc[unknown & ~positive] = np.nan
        values.loc[positive] = 1
        result[f"{prefix}_{window}d"] = values
    return result


def admission_history_features(predictors, settings):
    """Derive only what reported month/year flags establish; do not invent dates."""
    options = settings.get("admission_history", {})
    empty = pd.Series(np.nan, index=predictors.index)
    month = predictors.get(options.get("month_column", "hospit_mes_previo"), empty)
    year = predictors.get(options.get("year_column", "hospit_ano_previo"), empty)
    for label, values in [("month", month), ("year", year)]:
        if not values.dropna().isin([0, 1]).all():
            raise ValueError(f"Previous admission {label} flag must be binary")
    conflict = month.eq(1) & year.eq(0)
    recent30 = month.mask(month.isna() & year.eq(0), 0).mask(conflict)
    recent90 = pd.Series(np.nan, index=predictors.index)
    recent90.loc[month.eq(1)] = 1
    recent90.loc[month.ne(1) & year.eq(0)] = 0
    recent90 = recent90.mask(conflict)
    result = pd.DataFrame({"prev_hospit_30d": recent30, "prev_hospit_90d": recent90}, index=predictors.index)
    return result, {"admission_history_policy": "30d uses the reported previous-month flag, or 0 if month is missing and year=0. 90d=1 if month=1; 90d=0 if year=0; otherwise unknown. Month=1/year=0 conflicts yield unknown windows.",
                    "admission_history_flag_conflicts": int(conflict.sum()),
                    }


def antibiotic_features(frame: pd.DataFrame, settings: dict[str, Any], domain: dict):
    """Summarize prior exposures; keep unavailable dates and measurements missing."""
    empty = pd.Series(np.nan, index=frame.index)
    index_date = parse_date(frame["fecha_hemocultivo"])
    aliases = settings.get("antibiotic_aliases", {})
    mapping = {}
    for source, family, english in domain["antimicrobial_groups"]:
        for name in [source if source not in {"A", "B"} else None, english]:
            if name:
                key = slug(name)
                mapping[aliases.get(key, key)] = family
    mapping.update(domain["antimicrobial_family_extensions"])
    groups = settings["antibiotic_family_groups"]
    result = pd.DataFrame(0, index=frame.index, columns=[f"prev_antib_{g}" for g in dict.fromkeys(groups.values())])
    count = pd.Series(0, index=frame.index)
    unknown = pd.Series(False, index=frame.index)
    unclassified = unknown.copy()
    timing_unknown = unknown.copy()
    recorded = unknown.copy()
    dates, resolved, broad_resolved = {}, {}, {}
    duration_missing = pd.Series(False, index=frame.index)
    excluded = 0
    slots = sorted({m.group(1) for c in frame for m in [re.match(
        r"^(?:antimicrobiano_previo_|atc_antib_prev_|dias_trat_antimicrobiano_|fecha_(?:inicio|fin)_antib_previo_|via_administ_antib_prev_)(\d+)$", c)] if m}, key=int)
    for slot in slots:
        names = frame.get(f"antimicrobiano_previo_{slot}", empty)
        codes = frame.get(f"atc_antib_prev_{slot}", empty)
        starts = parse_date(frame.get(f"fecha_inicio_antib_previo_{slot}", empty))
        ends = parse_date(frame.get(f"fecha_fin_antib_previo_{slot}", empty))
        raw_duration = pd.to_numeric(frame.get(f"dias_trat_antimicrobiano_{slot}", empty).astype(str).str.replace(",", ".", regex=False), errors="coerce").replace([np.inf, -np.inf], np.nan)
        exists = names.notna() | codes.notna() | starts.notna() | ends.notna() | raw_duration.notna()
        recorded |= exists
        # A future/same-day start is not prior; absent starts can use prior ends.
        eligible = exists & (starts.lt(index_date) | (starts.isna() & (ends.lt(index_date) | ends.isna())))
        excluded += int((exists & ~eligible).sum())
        timing_unknown |= eligible & starts.isna() & ends.isna()
        dates[slot] = ends.where(ends.lt(index_date) & (starts.isna() | ends.ge(starts))).fillna(starts.where(starts.lt(index_date))).where(eligible)
        # Never include eventual total duration of a course ending after prediction.
        duration = raw_duration.where(eligible & raw_duration.ge(0) & (ends.isna() | ends.lt(index_date)))
        duration_missing |= eligible & duration.isna()
        for idx in frame.index[eligible]:
            drugs = str(names.at[idx]).split(";") if pd.notna(names.at[idx]) else []
            atcs = str(codes.at[idx]).split(";") if pd.notna(codes.at[idx]) else []
            n = max(len(drugs), len(atcs), 1)
            count.at[idx] += n
            for position in range(n):
                name = slug(re.sub(r"\(.*?\)", "", drugs[position])) if position < len(drugs) else ""
                # Ambiguous multi-name/code alignment must not attach the wrong ATC.
                code = atcs[position].strip().upper() if (not drugs or len(atcs) == len(drugs)) and position < len(atcs) else ""
                drug = settings.get("antibiotic_atc_names", {}).get(code, aliases.get(name, name))
                family = mapping.get(drug, "Otros_no_clasificados")
                broad = groups.get(family, "Otros_no_clasificados")
                resolved[drug or code or "missing_drug"] = family
                broad_resolved[drug or code or "missing_drug"] = broad
                if drug not in mapping or family not in groups:
                    unknown.at[idx] = True
                    unclassified.at[idx] = True
                result.at[idx, f"prev_antib_{broad}"] = 1
    family_columns = result.columns.tolist()
    result[family_columns] = result[family_columns].where(count.gt(0), axis=0)
    result["prev_antib_yes_no"] = (
        count.gt(0)
        .astype(float)
        .where(recorded))
    result["prev_antib_num_exposiciones"] = count
    result["prev_antib_num_familias"] = (
        result[family_columns]
        .sum(axis=1, min_count=1)
        .where(recorded))
    latest = pd.DataFrame(dates, index=frame.index).max(axis=1) if dates else pd.Series(pd.NaT, index=frame.index)
    days_since_last = (index_date - latest).dt.days
    antibiotic_recency = recency_features(days_since_last, count.gt(0), timing_unknown,
        "prev_antib", settings.get("history_windows_days", [30, 90]))
    for column in antibiotic_recency:
        # Keep only the binary form; the numeric 0/1 copy duplicated the
        # corresponding yes/no feature in every exported table.
        result[f"{column}_yes_no"] = antibiotic_recency[column].gt(0).astype(float).where(
            antibiotic_recency[column].notna())
        if column == "prev_antib_30d":
            result[column] = result[f"{column}_yes_no"]
    return result, {
        "antimicrobial_drug_family_map": resolved, "antimicrobial_drug_group_map": broad_resolved,
        "antimicrobial_family_source": domain["family_source"],
        "rows_with_antibiotic_history": int(recorded.sum()),
        "antibiotic_recency_states": {"no_recorded_prior_history": int(count.eq(0).sum()),
            "history_without_any_valid_prior_date": int((count.gt(0) & days_since_last.isna()).sum()),
            "history_with_a_valid_prior_date": int((count.gt(0) & days_since_last.notna()).sum()),
            "history_with_any_unknown_date": int(timing_unknown.sum())},
        "rows_with_unknown_antibiotic_family_mapping": frame.index[unknown].tolist(),
        "rows_with_unclassified_previous_antibiotic": frame.index[unclassified].tolist(),
        "rows_with_unknown_antibiotic_timing": int(timing_unknown.sum()),
        "rows_with_incomplete_antibiotic_duration": int(duration_missing.sum()),
        "antibiotic_entries_on_or_after_index": excluded,
    }


def evidence_flag(values: pd.Series) -> pd.Series:
    """Recorded positive/explicit negative/unknown, without treating blanks as no."""
    normalized = values.map(lambda value: slug(value) if pd.notna(value) else "")
    unknown = normalized.isin(["", "nan", "none", "unknown", "desconocido", "no_consta", "no_disponible", "pendiente"])
    negative = normalized.isin(["0", "no", "negativo", "negativa", "ninguno", "ninguna", "sin_crecimiento", "sin_resistencia", "sin_resistencias", "sensible", "sensible_a_todos"])
    return pd.Series(np.where(unknown, np.nan, np.where(negative, 0.0, 1.0)), index=values.index)


def organism_name_phenotypes(value: Any, options: dict, hospital: Any = None) -> set[str]:
    """Extract only explicit positive resistance annotations, preserving raw names."""
    if pd.isna(value):
        return set()
    labels = set()
    for part in re.split(r"[;,|]+", str(value)):
        text = slug(part)
        negative = options.get("organism_resistance_nonpositive_pattern")
        if negative and re.search(negative, text):
            continue
        labels.update(label for label, pattern in options.get("organism_resistance_patterns", {}).items()
                      if re.search(pattern, text))
        for rule in options.get("hospital_organism_resistance_rules", {}).get(str(hospital), []):
            if re.fullmatch(rule["organism_pattern"], text) and re.search(rule["annotation_pattern"], text):
                labels.add(rule["phenotype"])
    return labels


def hospital_phenotype(organism: Any, phenotype: Any, hospital: Any, options: dict):
    """Resolve confirmed species/site aliases only when all organisms match the rule.

    Mixed-species phenotypes have no isolate alignment, so retain their raw codes.
    """
    if pd.isna(organism) or pd.isna(phenotype):
        return phenotype
    parts = [slug(part) for part in re.split(r"[;,|]+", str(organism)) if part.strip()]
    for rule in options.get("hospital_organism_resistance_rules", {}).get(str(hospital), []):
        if parts and all(re.fullmatch(rule["organism_pattern"], part) for part in parts):
            tokens = re.split(r"[;,|]+|\s+y\s+", str(phenotype), flags=re.IGNORECASE)
            aliases = rule.get("phenotype_aliases", {})
            if not any(slug(token) in aliases for token in tokens):
                return phenotype
            return "; ".join(aliases.get(slug(token), token.strip()) for token in tokens)
    return phenotype


def microbiology_features(frame: pd.DataFrame, settings: dict[str, Any],
                          source_frame: pd.DataFrame | None = None):
    """Compact documented-evidence flags; zeros are not confirmed clinical negatives."""
    options = settings.get("microbiology", {})
    empty = pd.Series(np.nan, index=frame.index)
    index_date = parse_date(frame["fecha_hemocultivo"])
    features, definitions, timing, unmapped = {}, {}, {}, set()
    embedded_audit = {}
    ambiguous_annotations = {}
    phenotype_alias_audit = {}
    trace = []
    source_frame = frame if source_frame is None else source_frame
    hospitals = frame.get("hospital", empty)
    clinical_resolution, clinical_audit = resolve_polymicrobial_episodes(frame.get("microorganismo", empty), options)

    def register(name, values, sources, rule, availability):
        features[name] = values.astype(float)
        definitions[name] = {"sources": sources, "rule": rule,
                             "availability": availability,
                             "zero_meaning": "No matching evidence among observed eligible results; missing source results remain NaN."}

    contexts = {
        "infec": [("microorganismo", "fenotipo_resistencia", "resultado_antibiograma_hemocultivo", "", pd.Series(True, index=frame.index))],
        "prev_infec": [], "otros": [],
    }
    # Find slots from every source, including resistance-only historical records.
    slots = sorted({match.group(1) for column in frame for match in [re.match(
        r"^(?:microorganism_episodio_previo_|feno_resist_infec_prev_|resultado_antibiograma_infec_previa_[rsi]_)(\d+)$", column)] if match}, key=int)
    for slot in slots:
        date = parse_date(frame.get(f"fecha_episodio_previo_{slot}", empty))
        contexts["prev_infec"].append((f"microorganism_episodio_previo_{slot}", f"feno_resist_infec_prev_{slot}",
                                      "resultado_antibiograma_infec_previa", f"_{slot}", (date.isna() | date.lt(index_date))))
    slots = sorted({match.group(1) for column in frame for match in [re.match(
        r"^(?:microorganismo_otros_cult_|fenotipo_resistencia_otros_|resultado_antibiograma_otros_[rsi]_)(\d+)$", column)] if match}, key=int)
    for slot in slots:
        date = parse_date(frame.get(f"fecha_otros_cultivos_{slot}", frame.get(f"fecha_ otros_cultivos_{slot}", empty)))
        contexts["otros"].append((f"microorganismo_otros_cult_{slot}", f"fenotipo_resistencia_otros_{slot}",
                                 "resultado_antibiograma_otros", f"_{slot}", date.le(index_date)))

    for context, entries in contexts.items():
        availability = {"prev_infec": "historical", "infec": "current_hemoculture_results", "otros": "other_culture_results"}[context]
        suffix = "_otros" if context == "otros" else ""
        historical = context == "prev_infec"
        resistance_prefix = "prev_resist" if historical else f"resistant{suffix}"
        previous_organism_names = {
            "Ecoli": "Escherichia_coli", "Kpneumoniae": "Klebsiella_pneumoniae",
            "Paeruginosa": "Pseudomonas_aeruginosa", "Saureus": "Staphylococcus_aureus",
        }
        organism_patterns = dict(options["organism_patterns"])
        if context == "infec" and options.get("clinical_polymicrobial_resolution", {}).get("enabled", False):
            organism_patterns.update(options["clinical_polymicrobial_resolution"].get("resolved_organism_patterns", {}))
        organism_flags = {label: pd.Series(False, index=frame.index) for label in organism_patterns}
        resistance_flags = {label: pd.Series(False, index=frame.index) for label in options["phenotype_patterns"]}
        organism_other = pd.Series(False, index=frame.index)
        phenotype_other = pd.Series(False, index=frame.index)
        organism_known = pd.Series(False, index=frame.index)
        phenotype_known = pd.Series(False, index=frame.index)
        resistance_any = pd.Series(False, index=frame.index)
        positive_slots = pd.Series(0, index=frame.index)
        sources = []
        for organism_col, phenotype_col, antibiogram_prefix, slot, eligible in entries:
            antibiogram_cols = [f"{antibiogram_prefix}_{kind}{slot}" for kind in "rsi"]
            sources.extend([organism_col, phenotype_col, *antibiogram_cols])
            organism = frame.get(organism_col, empty)
            resolved_organism = clinical_resolution.microorganismo_recoded if context == "infec" else organism
            raw_phenotype = frame.get(phenotype_col, empty)
            phenotype = pd.Series([hospital_phenotype(org, pheno, hospital, options)
                                   for org, pheno, hospital in zip(organism, raw_phenotype, hospitals)], index=frame.index)
            corrected = raw_phenotype.notna() & phenotype.ne(raw_phenotype) & eligible
            for idx in frame.index[corrected]:
                key = f"{hospitals.at[idx]} | {organism.at[idx]} | {raw_phenotype.at[idx]} -> {phenotype.at[idx]}"
                counts = phenotype_alias_audit.setdefault(context, {})
                counts[key] = counts.get(key, 0) + 1
            organism_evidence = evidence_flag(organism)
            phenotype_evidence = evidence_flag(phenotype)
            embedded = pd.Series([organism_name_phenotypes(value, options, hospital)
                                  for value, hospital in zip(organism, hospitals)], index=frame.index)
            # Audit unresolved bare MR annotations; confirmed site/species aliases are explicit.
            for idx in frame.index[eligible]:
                if pd.isna(organism.at[idx]):
                    continue
                for part in re.split(r"[;,|]+", str(organism.at[idx])):
                    if re.search(r"(?:^|_)mr(?:_|$)", slug(part)) and not organism_name_phenotypes(part, options, hospitals.at[idx]):
                        ambiguous_annotations.setdefault(context, set()).add(str(organism.at[idx]))
            # Trace every source slot, including missing and timing-excluded values.
            # Labels describe the mapping; eligibility separately determines feature use.
            for row_number, idx in enumerate(frame.index):
                org = organism.at[idx]
                resolved_org = resolved_organism.at[idx]
                pheno = phenotype.at[idx]
                organism_labels, unknown_organisms = set(), []
                if organism_evidence.at[idx] == 1:
                    for part in re.split(r"[;,|+]+", str(resolved_org)):
                        if not slug(part):
                            continue
                        labels = {label for label, pattern in organism_patterns.items()
                                  if re.search(pattern, slug(part))}
                        organism_labels.update(labels)
                        if not labels:
                            unknown_organisms.append(part.strip())
                phenotype_labels, unknown_phenotypes = set(), []
                if phenotype_evidence.at[idx] == 1:
                    phenotype_labels = {label for label, pattern in options["phenotype_patterns"].items()
                                        if re.search(pattern, slug(pheno))}
                    unknown_phenotypes = [token.strip() for token in
                        re.split(r"[;,|]+|\s+y\s+", str(pheno), flags=re.IGNORECASE)
                        if token.strip() and not any(re.search(pattern, slug(token))
                            for pattern in options["phenotype_patterns"].values())]
                def source_value(column):
                    return source_frame.at[idx, column] if column in source_frame else None
                record = {"row_number": row_number,
                          "source_row_number": source_value("source_row_number"),
                          **{key: frame.at[idx, key] if key in frame else None for key in
                             ["episode_id", "hospital", "record_id", "fecha_ingreso", "fecha_hemocultivo"]},
                          "context": context, "slot": slot.lstrip("_"),
                          "source_sheet": source_value(f"microbiology_prev_source_sheet{slot}") if context == "prev_infec" else None,
                          "source_sheet_rows": source_value(f"microbiology_prev_source_rows{slot}") if context == "prev_infec" else None,
                          "organism_column": organism_col, "phenotype_column": phenotype_col,
                          "organism_raw": source_value(organism_col),
                          "phenotype_raw": source_value(phenotype_col),
                          "organism_cleaned": org, "phenotype_cleaned": raw_phenotype.at[idx],
                          "organism_resolved": resolved_org,
                          "clinical_rule_status": clinical_resolution.at[idx, "microorganismo_clinical_rule_status"] if context == "infec" else "not_applicable",
                          "organism_normalized": slug(org) if pd.notna(org) else "",
                          "phenotype_resolved": pheno,
                          "phenotype_normalized": slug(pheno) if pd.notna(pheno) else "",
                          "phenotype_alias_applied": bool(pd.notna(raw_phenotype.at[idx]) and pheno != raw_phenotype.at[idx]),
                          "organism_evidence": organism_evidence.at[idx],
                          "phenotype_evidence": phenotype_evidence.at[idx],
                          "eligible_by_timing": bool(eligible.at[idx]),
                          "context_in_predictors": context == "prev_infec" or
                              (context == "infec" and options.get("include_current_results", False))}
                for key, values in {"organism_labels": organism_labels,
                                    "phenotype_labels": phenotype_labels,
                                    "organism_embedded_phenotypes": embedded.at[idx],
                                    "unmapped_organisms": unknown_organisms,
                                    "unmapped_phenotypes": unknown_phenotypes}.items():
                    record[key] = json.dumps(sorted(values), ensure_ascii=False)
                trace.append(record)
            embedded_known = embedded.map(bool) & eligible
            phenotype_known |= embedded_known
            resistance_any |= embedded_known
            for label in resistance_flags:
                resistance_flags[label] |= embedded.map(lambda labels: label in labels) & eligible
            for idx in frame.index[embedded_known]:
                values = embedded_audit.setdefault(context, {})
                name = str(organism.at[idx])
                values[name] = sorted(set(values.get(name, [])) | embedded.at[idx])
            ast = pd.DataFrame({col: evidence_flag(frame.get(col, empty)) for col in antibiogram_cols})
            recorded = organism_evidence.notna() | phenotype_evidence.notna() | ast.notna().any(axis=1)
            timing[organism_col] = int((recorded & ~eligible).sum())
            organism_known |= organism_evidence.notna() & eligible
            phenotype_known |= phenotype_evidence.notna() & eligible
            positive_slots += (organism_evidence.eq(1) & eligible).astype(int)
            resistance_any |= (phenotype_evidence.eq(1) | ast[antibiogram_cols[0]].eq(1)) & eligible
            # Split organism lists before matching so a mixed known/other culture retains both.
            parts = resolved_organism.fillna("").astype(str).str.split(r"[;,|+]+")
            for idx in frame.index[eligible & organism_evidence.eq(1)]:
                for part in parts.at[idx]:
                    text = slug(part)
                    if not text:
                        continue
                    labels = [label for label, pattern in organism_patterns.items() if re.search(pattern, text)]
                    for label in labels:
                        organism_flags[label].at[idx] = True
                    if not labels:
                        organism_other.at[idx] = True
            normalized = phenotype.map(lambda value: slug(value) if pd.notna(value) else "")
            matched = pd.Series(False, index=frame.index)
            for label, pattern in options["phenotype_patterns"].items():
                hit = normalized.str.contains(pattern, regex=True) & phenotype_evidence.eq(1)
                matched |= hit
                resistance_flags[label] |= hit & eligible
            unknown_label = phenotype_evidence.eq(1) & ~matched & eligible
            phenotype_other |= unknown_label
            unmapped.update(phenotype[unknown_label].dropna().unique())
            # A known label must not hide an additional unclassified code, e.g. BLEE,ERNC.
            for idx in frame.index[phenotype_evidence.eq(1) & eligible]:
                for token in re.split(r"[;,|]+|\s+y\s+", str(phenotype.at[idx]), flags=re.IGNORECASE):
                    token = token.strip()
                    if token and not any(re.search(pattern, slug(token)) for pattern in options["phenotype_patterns"].values()):
                        phenotype_other.at[idx] = True
                        unmapped.add(token)
        sources = [col for col in sources if col in frame]
        for label, values in organism_flags.items():
            name = previous_organism_names.get(label, label) if historical else label
            rule = ("Current organism clinical label from configured workbook combinations; unlisted combinations retain original labels."
                    if context == "infec" and clinical_audit["enabled"] else "Any matching organism across eligible slots; all historical slots merged by OR.")
            register(f"{context}_{name}", values.where(organism_known), sources, rule, availability)
        register(f"{context}_Other", organism_other.where(organism_known), sources, "Any recorded organism outside the configured groups.", availability)
        if context != "infec":
            register(f"{context}_positive_slots", positive_slots.where(organism_known), sources, "Number of eligible slots with an organism; not a count of unique infections.", availability)
        for label, values in resistance_flags.items():
            name = f"multiresistant{suffix}" if label == "MDR" and not historical else f"{resistance_prefix}_{label}"
            register(name, values.where(phenotype_known | organism_known), sources, "Any matching recorded phenotype or explicit resistance annotation in an organism name across eligible slots; MDR is not inferred from susceptibility counts.", availability)
        if not historical:
            register(f"{resistance_prefix}_Other", phenotype_other.where(phenotype_known | organism_known), sources, "Any unclassified recorded resistance phenotype.", availability)
        register("prev_resist_yes_no" if historical else f"{resistance_prefix}_any", resistance_any.where(phenotype_known | organism_known | resistance_any), sources, "Any recorded resistant drug or resistance phenotype across eligible slots.", availability)
    for name, definition in definitions.items():
        if name.startswith(("resistant_", "multiresistant", "prev_resist_")):
            definition["zero_meaning"] = "No matching resistance detected among eligible organism or phenotype records; absent records remain missing. Not proof of susceptibility."
    full = pd.DataFrame(features, index=frame.index)
    for source, alias in {
        "infec_Klebsiella_p": "infec_Kpneumoniae",
        "infec_Pseudomonas_a": "infec_Paeruginosa",
        "infec_Staphylococcus_a": "infec_Saureus",
        "infec_Acinetobacter_b": "infec_Acinetobacter_baumannii",
        "prev_infec_Klebsiella_p": "prev_infec_Klebsiella_pneumoniae",
        "prev_infec_Pseudomonas_a": "prev_infec_Pseudomonas_aeruginosa",
        "prev_infec_Staphylococcus_a": "prev_infec_Staphylococcus_aureus",
        "prev_infec_Acinetobacter_b": "prev_infec_Acinetobacter_baumannii",
    }.items():
        if source in full and alias not in full:
            full[alias] = full[source]
            definitions[alias] = dict(definitions[source])
    include_current = options.get("include_current_results", False)
    selected = [name for name, definition in definitions.items() if definition["availability"] == "historical" or
                (include_current and definition["availability"] == "current_hemoculture_results")]
    for name, definition in definitions.items():
        definition["included_in_predictors"] = name in selected
    return full, full[selected].copy(), {
        "microbiology_trace": trace,
        "clinical_polymicrobial_resolution": clinical_audit,
        "engineered_feature_definitions": definitions,
        "microbiology_excluded_by_sample_timing": timing,
        "unmapped_phenotype_values": sorted(unmapped),
        "organism_name_resistance_annotations": embedded_audit,
        "hospital_phenotype_aliases_applied": phenotype_alias_audit,
        "ambiguous_organism_resistance_annotations": {context: sorted(values) for context, values in ambiguous_annotations.items()},
        "microbiology_availability_assumption": "Current hemoculture organism and resistance results assumed available at prediction; other cultures remain audit-only." if include_current else "Current/other results are audit-only.",
        "microbiology_evidence_policy": "1=qualifying documented evidence, 0=no matching evidence among observed eligible results. Missing source results remain NaN; no coverage indicators are generated. Known historical dates must precede index culture; undated previous records are retained and audited. Release timestamps unavailable.",
        "engineered_feature_counts": {name: {str(value): int(count) for value, count in full[name].value_counts(dropna=False).items()} for name in full},
    }


def infection_history_features(frame, settings):
    """Summarize previous infection history without inferring a previous infection focus.

    The source files provide previous specimens (``especimen_previo_*``), not an
    explicit previous infection focus. Therefore specimen values are never mapped
    to ``prev_foco_*`` predictors. We retain only history/recency summaries that
    are supported directly by the repeated previous-infection slots.
    """
    empty = pd.Series(np.nan, index=frame.index)
    index_date = parse_date(frame.fecha_hemocultivo)
    result = pd.DataFrame(index=frame.index)
    count = pd.Series(0, index=frame.index)
    unknown = pd.Series(False, index=frame.index)
    timing = unknown.copy()
    dates = {}

    slots = sorted({m.group(1) for c in frame for m in [re.match(
        r"^(?:fecha_episodio_previo_|especimen_previo_|cultivo_previo_|microorganism_episodio_previo_|feno_resist_infec_prev_|area_hosp_infecc_previa_|resultado_antibiograma_infec_previa_[rsi](?:_cmi)?_)(\d+)$", c)] if m}, key=int)

    organism_patterns = "|".join(settings["microbiology"]["organism_patterns"].values())
    phenotype_patterns = "|".join(settings["microbiology"]["phenotype_patterns"].values())

    for slot in slots:
        date = parse_date(frame.get(f"fecha_episodio_previo_{slot}", empty))
        prefixes = (
            "fecha_episodio_previo_",
            "especimen_previo_",
            "cultivo_previo_",
            "microorganism_episodio_previo_",
            "feno_resist_infec_prev_",
            "area_hosp_infecc_previa_",
            "resultado_antibiograma_infec_previa_",
        )
        cols = [c for c in frame if c.startswith(prefixes) and c.rsplit("_", 1)[-1] == slot]
        exists = frame[cols].notna().any(axis=1)
        eligible = exists & (date.isna() | date.lt(index_date))
        timing |= exists & date.isna()
        count += eligible.astype(int)
        dates[slot] = date.where(eligible)

        # Audit only whether recorded organism/resistance labels fall outside the
        # configured vocabularies. Specimen values are deliberately not treated
        # as infection-focus information.
        organism = frame.get(f"microorganism_episodio_previo_{slot}", empty)
        phenotype = frame.get(f"feno_resist_infec_prev_{slot}", empty)
        org_match = organism.fillna("").map(slug).str.contains(organism_patterns, regex=True)
        res_match = phenotype.fillna("").map(slug).str.contains(phenotype_patterns, regex=True)
        unknown |= eligible & (
            (evidence_flag(organism).eq(1) & ~org_match)
            | (evidence_flag(phenotype).eq(1) & ~res_match)
        )

    # Antibiotic dates proxy missing infection dates. Treatment slots are
    # independent of microbiology slots and never supply organism evidence.
    proxy_rows = pd.Series(False, index=frame.index)
    proxy_columns = settings.get("infection_date_proxy_columns", {
        "ryc": "fecha_fin_antib_previo_", "vh": "fecha_inicio_antib_previo_"})
    hospitals = frame.get("hospital", pd.Series("", index=frame.index))
    actual_latest = pd.DataFrame(dates, index=frame.index).max(axis=1) if dates else pd.Series(pd.NaT, index=frame.index)
    proxy_allowed = hospitals.isin(proxy_columns) & actual_latest.isna()
    proxy_dates = {}
    for hospital, prefix in proxy_columns.items():
        for column in frame:
            if re.fullmatch(re.escape(prefix) + r"\d+", column):
                date = parse_date(frame[column])
                proxy_dates[column] = date.where(proxy_allowed & hospitals.eq(hospital) & date.lt(index_date))
    if proxy_dates:
        proxy_frame = pd.DataFrame(proxy_dates, index=frame.index)
        proxy_latest = proxy_frame.max(axis=1)
        proxy_rows = proxy_latest.notna()
        dates["antibiotic_proxy"] = proxy_latest
        count.loc[proxy_rows & count.eq(0)] = 1
        timing.loc[proxy_rows] = False
    else:
        proxy_frame = pd.DataFrame(index=frame.index)

    result["prev_infec_yes_no"] = count.gt(0).astype(int)
    result["prev_infec_num_slots"] = count.where(count.gt(0), 0).astype(float)
    latest = pd.DataFrame(dates, index=frame.index).max(axis=1) if dates else pd.Series(pd.NaT, index=frame.index)
    result["prev_infec_dias_desde_ultima"] = (index_date - latest).dt.days
    dated_frame = pd.concat([pd.DataFrame(dates, index=frame.index).drop(columns="antibiotic_proxy", errors="ignore"), proxy_frame], axis=1)
    for window in settings.get("history_windows_days", [30, 90]):
        if not isinstance(window, int) or window <= 0:
            raise ValueError("History windows must be positive integer days")
        within = dated_frame.ge(index_date - pd.Timedelta(days=window), axis=0) & dated_frame.lt(index_date, axis=0)
        # A distinct date is one observable event; repeated antibiotic courses
        # on that date must not multiply the proxy count.
        window_counts = dated_frame.where(within).nunique(axis=1).astype(float)
        unknown_window = count.gt(0) & timing & window_counts.eq(0)
        # A no-history row remains unavailable unless the downstream RYC rule
        # explicitly establishes that missing previous history means zero.
        window_counts = window_counts.mask(count.eq(0) | unknown_window)
        result[f"prev_infec_{window}d_counts"] = window_counts
        result[f"prev_infec_{window}d_yes_no"] = window_counts.gt(0).astype(float).where(window_counts.notna())

    return result, {
        "infection_date_proxy": {
            "source_columns_by_hospital": proxy_columns,
            "rows": int(proxy_rows.sum()),
            "policy": "RYC prior antibiotic end dates and VH prior antibiotic start dates proxy missing previous culture dates; strictly before index culture. Window counts represent distinct dated events, not verified infections. Independent treatment and microbiology slots are never paired. No organism/resistance inference.",
        },
        "infection_recency_states": {
            "no_recorded_prior_history": int(count.eq(0).sum()),
            "history_without_any_valid_prior_date": int((count.gt(0) & result["prev_infec_dias_desde_ultima"].isna()).sum()),
            "history_with_a_valid_prior_date": int((count.gt(0) & result["prev_infec_dias_desde_ultima"].notna()).sum()),
            "history_with_any_unknown_date": int(timing.sum()),
        },
        "rows_with_unclassified_previous_infection": frame.index[unknown].tolist(),
        "previous_infection_count_policy": (
            "Count occupied eligible previous-infection slots, including organism- or "
            "resistance-only records; a qualifying antibiotic proxy establishes at least one history record when no slot exists. Not necessarily unique clinical infections. "
            "Previous specimen fields are not interpreted as previous infection focus."
        ),
    }


CANCER_SOURCE_COLUMNS = (
    "neoplasia", "neoplasia_tratamiento_activo", "neoplasia_solida_metastasica",
    "neoplasia_solida_no_metastasica",
)


def cancer_indicator(frame, columns=CANCER_SOURCE_COLUMNS):
    """Any positive neoplasia wins; zero requires complete observed negatives."""
    available = [column for column in columns if column in frame]
    if not available:
        return pd.Series(np.nan, index=frame.index, dtype=float)
    values = frame[available].apply(lambda series: pd.to_numeric(
        series.astype("string").str.strip().str.lower().replace(
            {"si": "1", "sí": "1", "yes": "1", "true": "1", "no": "0", "false": "0"}),
        errors="coerce"))
    positive = values.eq(1).fillna(False).any(axis=1)
    negative = values.eq(0).fillna(False).all(axis=1)
    result = pd.Series(np.nan, index=frame.index, dtype=float)
    result.loc[negative] = 0.0
    result.loc[positive] = 1.0
    return result


HEPATOPATHY_SOURCE_COLUMNS = ("hepatopatia_ligera", "hepatopatia_moderada_o_grave")


def hepatopathy_features(frame):
    """Explicit data-owner rule: missing severity flags mean zero."""
    result = pd.DataFrame(index=frame.index)
    for column in HEPATOPATHY_SOURCE_COLUMNS:
        values = frame.get(column, pd.Series(np.nan, index=frame.index))
        values = values.astype("string").str.strip().str.lower().replace(
            {"si": "1", "sí": "1", "yes": "1", "true": "1", "no": "0", "false": "0"})
        result[column] = pd.to_numeric(values, errors="coerce").fillna(0).astype(float)
    result["hepatopatia_yes_no"] = result.eq(1).any(axis=1).astype(float)
    return result


def clinical_features(predictors, settings):
    options = settings["clinical_features"]
    result = {}
    for name, rule in options["binary_rules"].items():
        if name == "cancer_yes_no":  # Redundant with the source neoplasia indicator.
            continue
        operators = set(rule) - {"column"}
        if not operators or not operators.issubset({"eq", "gt", "ge", "lt", "le"}):
            raise ValueError(f"Invalid clinical comparison rule for {name}: {rule}")
        values = predictors.get(rule["column"], pd.Series(np.nan, index=predictors.index))
        positive = pd.Series(False, index=predictors.index)
        for op in ["eq", "gt", "ge", "lt", "le"]:
            if op in rule:
                positive |= getattr(values, op)(rule[op])
        result[name] = positive.astype(float).where(values.notna())
    devices = predictors.reindex(columns=options["device_columns"])
    # Partial missingness must not silently lower device burden.
    result["carga_dispositivos"] = devices.where(devices.isin([0, 1])).sum(axis=1, min_count=len(devices.columns))
    return pd.DataFrame(result, index=predictors.index)


def mortality_values(values: pd.Series) -> pd.Series:
    """Normalize numeric and boolean mortality flags without imputing unknowns."""
    normalized = values.astype("string").str.strip().str.lower()
    normalized = normalized.mask(normalized.eq(""))
    normalized = normalized.replace({"false": "0", "true": "1"})
    numeric = pd.to_numeric(normalized, errors="coerce").astype(float)
    invalid = normalized.notna() & (numeric.isna() | ~numeric.isin([0, 1]))
    if invalid.any():
        unexpected = sorted(normalized[invalid].unique().tolist())
        raise ValueError(f"mortalidad must contain 0, 1, False, True, or missing values; unexpected values: {unexpected}")
    return numeric


def mortality_targets(frame: pd.DataFrame, config: dict[str, Any]) -> pd.DataFrame:
    raw = mortality_values(frame["mortalidad"])
    death = parse_date(frame["fecha_mortalidad"])
    targets = pd.DataFrame(index=frame.index)
    targets["mortalidad_any"] = raw.mask(death.notna(), 1)
    settings = config["targets"]["early_mortality"]
    for reference, prefix in [("fecha_ingreso", "admission")]:
        days = (death - parse_date(frame[reference])).dt.days
        for window in settings.get("windows_days", [7, 14, 30]):
            name = settings["columns"][f"{prefix}_{window}"]
            values = pd.Series(np.nan, index=frame.index)
            values.loc[targets.mortalidad_any.eq(0)] = 0
            known = targets.mortalidad_any.eq(1) & days.ge(0)
            values.loc[known] = days.loc[known].le(window).astype(int)
            targets[name] = values
    return targets


def create_hospitalization_duration_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Create cumulative prolonged-stay indicators from the supplied duration."""
    result = frame.copy()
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



def apply_hospital_laboratory_corrections(frame: pd.DataFrame, settings: dict[str, Any]):
    """Apply configured hospital-specific laboratory corrections and audit them."""
    corrections = []
    hospitals = frame["hospital"].astype("string").str.strip().str.casefold()
    for rule in (settings.get("laboratory_corrections") or []):
        hospital = str(rule["hospital"]).strip().casefold()
        column = str(rule["column"])
        operation = rule["operation"]
        value = float(rule["value"])
        if column not in frame.columns:
            corrections.append({
                "hospital": hospital,
                "column": column,
                "operation": operation,
                "value": value,
                "matched_rows": 0,
                "changed_rows": 0,
                "status": "column_absent",
                "reason": rule.get("reason"),
            })
            continue
        scope = hospitals.eq(hospital)
        numeric = pd.to_numeric(frame[column], errors="coerce")
        valid = scope & numeric.notna()
        if operation == "upper_limit_to_nan":
            changed = valid & numeric.gt(value)
            corrected = numeric.mask(numeric.gt(value))
        elif operation == "multiply":
            changed = valid
            corrected = numeric * value
        else:
            raise ValueError(f"Unsupported laboratory correction operation: {operation}")
        frame.loc[changed, column] = corrected.loc[changed].map(
            lambda item: np.nan if pd.isna(item) else str(item)
        )
        before = numeric.loc[valid]
        after = corrected.loc[valid]
        corrections.append({
            "hospital": hospital,
            "column": column,
            "operation": operation,
            "value": value,
            "matched_rows": int(scope.sum()),
            "numeric_rows": int(valid.sum()),
            "changed_rows": int(changed.sum()),
            "before_min": float(before.min()) if not before.empty else None,
            "before_max": float(before.max()) if not before.empty else None,
            "after_min": float(after.min()) if not after.empty else None,
            "after_max": float(after.max()) if not after.empty else None,
            "status": "applied",
            "reason": rule.get("reason"),
        })
    return frame, {
        "rules": corrections,
        "policy": "Configured laboratory corrections are applied after missing-token normalization and before numeric predictor encoding. Rules are restricted by hospital and are recorded with row counts and value ranges.",
    }


# Keep the legacy CSV module as a compatibility adapter. These source-neutral
# rules are the single implementation used by both ingestion paths.
slug = _neutral_features.slug
parse_date = _neutral_features.parse_date
consciousness_flag = _neutral_features.consciousness_flag
resolve_polymicrobial_episodes = _neutral_features.resolve_polymicrobial_episodes
HEPATOPATHY_SOURCE_COLUMNS = _neutral_features.HEPATOPATHY_SOURCE_COLUMNS
hepatopathy_features = _neutral_features.hepatopathy_features
mortality_values = _neutral_features.mortality_values
mortality_targets = _neutral_features.mortality_targets
create_hospitalization_duration_flags = _neutral_features.create_hospitalization_duration_flags


def preprocess_csv(input_path: Path, output_path: Path, config: dict[str, Any], config_path: Path,
                   hospital: str | None = None):
    settings = config["merged_csv"]
    domain = load_domain_config(config)
    frame = pd.read_csv(input_path, dtype=str, keep_default_na=False)
    source_rows = len(frame)
    source_positions = pd.Series(np.arange(source_rows), index=frame.index)
    excluded_hospitals, hospital_filter_audit = exclude_configured_hospitals(frame, config)
    source_positions = source_positions.loc[~excluded_hospitals].reset_index(drop=True)
    frame = frame.loc[~excluded_hospitals].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No input episodes remain after configured hospital exclusions")
    excluded_records, exclusion_audit = exclude_study_records(frame, settings)
    source_positions = source_positions.loc[~excluded_records].reset_index(drop=True)
    frame = frame.loc[~excluded_records].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No input episodes remain after study record exclusions")
    # Select before cleaning hundreds of columns; retain original CSV row positions.
    if hospital is not None:
        if hospital not in {"vr", "rs", "ryc", "vh", "sc"}:
            raise ValueError(f"Unknown hospital: {hospital}")
        hospital_column = "hospital" if "hospital" in frame else "hospital_cohort"
        if hospital_column not in frame:
            raise ValueError("Missing required CSV columns: ['hospital']")
        selected = frame[hospital_column].str.strip().str.casefold().eq(hospital)
        source_positions = source_positions.loc[selected].reset_index(drop=True)
        frame = frame.loc[selected].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"No input episodes for hospital: {hospital}")
    # Select focus levels on the pooled input so hospital exports share a schema.
    unknown_labels = {"", "desconocido", "desconocida", "foco_desconocido", "unknown", "missing", "no_consta", "no_disponible"}
    main_focus = settings.get("main_focus_categories")
    if main_focus is None:
        pooled = pd.read_csv(input_path, usecols=lambda c: c == "foco", dtype=str).get("foco", pd.Series(dtype=str)).dropna().map(slug)
        main_focus = pooled[~pooled.isin(unknown_labels)].value_counts().head(5).index.tolist()
    source_frame = frame.copy()
    source_frame["source_row_number"] = source_positions
    frame = frame.drop(columns=[
        "has_cancer", "cancer_yes_no", "hepatopatia_yes_no", "prev_infec_dias_desde_ultima",
        "mortalidad_30_dias_sqlite", "mortalidad_30_dias_sqlite_mismatch",
        "prev_infec_30d", "prev_infec_90d",
    ], errors="ignore")
    frame = frame.drop(columns=[c for c in frame if c.startswith("puntaje_child_pugh") or c == "prev_resist_Other"
        or (c.startswith("prev_antib_") and (c.endswith("_dias") or "_dias_desde_" in c))])
    # Previous infection focus is unavailable; discard stale upstream features.
    frame = frame.drop(columns=[c for c in frame if c.lower().startswith(("prev_foco_", "foco_prev_"))])
    frame = frame.drop(columns=frame.filter(regex=r"^mortalidad_(?:(?:14|30)_)?dias_desde_.+$").columns)
    frame = frame.apply(lambda values: values.str.strip())
    frame = frame.mask(frame.isin(settings["missing_tokens"]))
    if "hospital" not in frame and "hospital_cohort" in frame:
        frame = frame.rename(columns={"hospital_cohort": "hospital"})
    invalid_microorganisms, microorganism_filter_audit = exclude_invalid_microorganisms(frame, settings)
    source_positions = source_positions.loc[~invalid_microorganisms].reset_index(drop=True)
    source_frame = source_frame.loc[~invalid_microorganisms].reset_index(drop=True)
    frame = frame.loc[~invalid_microorganisms].reset_index(drop=True)
    if frame.empty:
        raise ValueError("No input episodes remain after valid microorganism filtering")
    age_filter = {
        "minimum_age": settings.get("minimum_age"),
        "column": "edad",
        "status": "not_configured",
        "input_rows": int(len(frame)),
    }
    minimum_age = settings.get("minimum_age")
    if minimum_age is not None and "edad" in frame.columns:
        age = pd.to_numeric(frame["edad"], errors="coerce")
        keep = age.ge(float(minimum_age))
        dropped = ~keep
        age_filter.update({
            "status": "applied",
            "output_rows": int(keep.sum()),
            "dropped_rows": int(dropped.sum()),
            "below_minimum_age_rows": int(age.lt(float(minimum_age)).sum()),
            "missing_or_invalid_age_rows": int(age.isna().sum()),
            "dropped_source_rows": source_positions.loc[dropped].astype(int).tolist(),
            "policy": "Retain only records with edad >= minimum_age; missing or invalid edad is excluded.",
        })
        source_positions = source_positions.loc[keep].reset_index(drop=True)
        frame = frame.loc[keep].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"No input episodes remain after minimum-age filtering (edad >= {minimum_age})")
    elif minimum_age is not None:
        age_filter.update({
            "status": "skipped_missing_column",
            "output_rows": int(len(frame)),
            "policy": "Minimum-age filtering was configured but edad was not present.",
        })
    else:
        age_filter["output_rows"] = int(len(frame))
    keys = list(dict.fromkeys("hospital" if key == "hospital_cohort" else key
                             for key in settings["episode_keys"]))
    missing = sorted(set(keys + ["mortalidad", "fecha_mortalidad"]) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required CSV columns: {missing}")
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError(f"Missing or duplicate episode keys: {keys}")
    if any(parse_date(frame[column]).isna().any() for column in ["fecha_ingreso", "fecha_hemocultivo"]):
        raise ValueError("Episode dates must be valid ISO dates")
    frame, laboratory_corrections_audit = apply_hospital_laboratory_corrections(frame, settings)
    frame = add_episode_id(frame, required=True, overwrite=True)
    if "somnolencia_estupor_coma" in frame:
        frame["somnolencia_estupor_coma"] = consciousness_flag(frame["somnolencia_estupor_coma"]).astype(str)
    mortality = mortality_targets(frame, config)
    targets = mortality.copy()
    if "duracion_hospitalizacion" in frame.columns:
        duration = pd.to_numeric(
            frame["duracion_hospitalizacion"].astype("string").str.replace(",", ".", regex=False),
            errors="coerce",
        )
        duration_frame = frame.copy()
        duration_frame["duracion_hospitalizacion"] = duration
        duration_frame = create_hospitalization_duration_flags(duration_frame)
        targets["duracion_hospitalizacion"] = duration
        for column in ("estancia_prolongada_7d", "estancia_prolongada_14d", "estancia_prolongada_30d"):
            targets[column] = duration_frame[column]
    missing_targets = set(config["targets"]["required_final_targets"]) - set(targets.columns)
    if missing_targets:
        raise ValueError(f"Required targets were not generated: {sorted(missing_targets)}")
    predictor_drugs, audit = antibiotic_features(frame, settings, domain)
    audit["study_record_exclusions"] = exclusion_audit
    audit["valid_microorganism_filter"] = microorganism_filter_audit
    clinical_resolution, _ = resolve_polymicrobial_episodes(frame.get("microorganismo", pd.Series(np.nan, index=frame.index)), settings.get("microbiology", {}))
    for column in clinical_resolution:
        frame[column] = clinical_resolution[column]
    audit_microbiology, predictor_microbiology, microbiology_audit = microbiology_features(frame, settings, source_frame)
    microbiology_trace = pd.DataFrame(microbiology_audit.pop("microbiology_trace"))
    audit.update(microbiology_audit)
    history, history_audit = infection_history_features(frame, settings)
    # Owner assumption: absent RYC previous-episode information means zero.
    has_explicit_history_match = "treatment_history_matched" in frame.columns
    no_current_microbiology_column = "microorganismo" not in frame.columns
    no_ryc_history = (
        frame.hospital.eq("ryc")
        & history["prev_infec_yes_no"].eq(0)
        & predictor_drugs["prev_antib_num_exposiciones"].fillna(0).eq(0)
        & (has_explicit_history_match | no_current_microbiology_column)
    )
    source_history = [c for c in frame if is_repeated_source(c) and not c.startswith(("microbiology_prev_", "microorganismo_otros", "fenotipo_resistencia_otros", "resultado_antibiograma_otros", "especimen_otros", "area_hosp_otros", "id_otros_cultivos"))]
    if source_history:
        no_ryc_history &= ~frame[source_history].notna().any(axis=1)
    missing_ryc_infection = frame.hospital.eq("ryc") & history["prev_infec_yes_no"].eq(0)
    history.loc[missing_ryc_infection, :] = np.nan
    zero_columns = set()
    for table in [predictor_drugs, audit_microbiology, predictor_microbiology, history]:
        columns = [c for c in table if c.startswith("prev_")
                   and not c.endswith("_dias") and "_dias_desde_" not in c]
        table.loc[no_ryc_history, columns] = 0.0
        zero_columns.update(columns)
    for column in audit_microbiology:
        microbiology_audit["engineered_feature_counts"][column] = {
            str(value): int(count) for value, count in audit_microbiology[column].value_counts(dropna=False).items()}
        if column in zero_columns:
            microbiology_audit["engineered_feature_definitions"][column]["zero_history_exception"] = "RYC: no recorded prior history implies zero indicators/counts/windows."
    audit["ryc_no_previous_history"] = {
        "rows": int(no_ryc_history.sum()),
        "episode_ids": frame.loc[no_ryc_history, "episode_id"].tolist(),
        "zero_columns": sorted(zero_columns),
        "policy": "No recorded RYC prior history: all previous-history indicators/counts/windows=0. Elapsed days remain unavailable. Observed history is preserved; other hospitals retain missingness.",
    }

    unknown_infection_rows = set(history_audit["rows_with_unclassified_previous_infection"])
    unknown_infection_rows.update(predictor_microbiology.index[
        predictor_microbiology["prev_infec_Other"].eq(1)].tolist())
    unknown_infection_rows.update(microbiology_trace.loc[
        microbiology_trace.context.eq("prev_infec") & microbiology_trace.eligible_by_timing
        & microbiology_trace.unmapped_phenotypes.ne("[]"), "row_number"].tolist())
    history_audit["rows_with_unclassified_previous_infection"] = sorted(unknown_infection_rows)
    audit.update(history_audit)
    audit.update({"processing_scope": hospital or "cohort", "source_input_rows": source_rows,
                  "input_rows": len(frame), "input_columns": len(frame.columns),
                  "cohort_counts": frame.hospital.value_counts().to_dict(),
                  "death_before_hemoculture": int((parse_date(frame.fecha_mortalidad) < parse_date(frame.fecha_hemocultivo)).sum()),
                  "mortality_flag_date_conflicts": int((mortality_values(frame.mortalidad).eq(0) & frame.fecha_mortalidad.notna()).sum())})
    audit["hospital_filter"] = hospital_filter_audit
    audit["age_filter"] = age_filter
    audit["hospital_specific_laboratory_corrections"] = laboratory_corrections_audit
    audit["invalid_death_dates"] = int((frame.fecha_mortalidad.notna() & parse_date(frame.fecha_mortalidad).isna()).sum())
    if audit["invalid_death_dates"] or audit["death_before_hemoculture"]:
        raise ValueError("Invalid death dates or death before prediction time; correct source records before preprocessing")
    full = pd.concat([frame.drop(columns=targets.columns, errors="ignore"), targets, predictor_drugs, audit_microbiology, history], axis=1)
    patterns = list(settings["exclude_predictors"])
    for name in ["drop_columns", "drop_patterns", "forbidden_predictor_columns"]:
        patterns += config["filtering"].get(name, [])
    if settings.get("drop_columns_file"):
        drop_file = config_path.parent / settings["drop_columns_file"]
        patterns += [line.strip() for line in drop_file.read_text().splitlines() if line.strip() and not line.lstrip().startswith("#")]
    patterns += ["treatment_history_matched", "hospital*", "centro", "record_id", "episode_*", "fecha_*", "mortalidad*",
                 "microorganismo*", "fenotipo_resistencia*", "resultado_antibiograma*",
                 "hemo_positivo_si_no", "duracion_uci",
                 "duracion_episodio_ingreso", "duracion_episodio_hemocultivo", "control_foco"]
    # Defensive exclusion independent of configured lists: no repeated source slots.
    patterns += [c for c in frame if is_repeated_source(c)]
    excluded = [column for column in frame if any(fnmatch.fnmatchcase(column.lower(), pattern.lower()) for pattern in patterns)]
    features = frame.drop(columns=excluded + list(targets.columns), errors="ignore")
    conversions: dict[str, int] = {}
    categories: dict[str, list[str]] = {}
    encoded: dict[str, pd.Series] = {}
    for column in features:
        values = features[column]
        if column in settings["categorical_columns"]:
            normalized = values.map(lambda value: slug(value) if pd.notna(value) else np.nan)
            normalized = normalized.mask(normalized.isin(["missing", "unknown", "desconocido", "no_consta", "no_disponible"]))
            if column == "area_hosp":
                area_map = {"uci": "uci_admission", "general": "general_admission", "urgencias": "urgencias_admission"}
                for label, feature in area_map.items():
                    encoded[feature] = normalized.eq(label).astype(float).where(normalized.isin(area_map))
                null_options = config.get("stratify_admission", {}).get("null_indicators_by_hospital", {}) or {}
                null_hospitals = {
                    str(value).strip().casefold()
                    for value in null_options.get("hospitals", [])
                    if str(value).strip()
                }
                if "hospital" in frame.columns:
                    selected_hospital = frame["hospital"].astype("string").str.strip().str.casefold().isin(null_hospitals)
                    for feature in null_options.get("columns", []):
                        if feature in encoded:
                            encoded[feature] = encoded[feature].mask(selected_hospital)
                categories[column] = list(area_map)
                continue
            if column == "foco":
                normalized = normalized.mask(normalized.isin(["desconocida", "foco_desconocido"]))
                normalized = normalized.where(normalized.isna() | normalized.isin(main_focus), "other")
            labels = [*main_focus, "other"] if column == "foco" else sorted(normalized.dropna().unique())
            categories[column] = labels
            if not labels:
                encoded[column] = pd.Series(np.nan, index=frame.index)
            for label in labels:
                name = "foco_other" if column == "foco" and label == "other" else f"{column}__{label}"
                encoded[name] = normalized.eq(label).astype(float).where(normalized.isin(categories[column]))
            continue
        # Normalize strings before replace can downcast an all-missing hospital column.
        normalized = values.str.lower().str.replace(",", ".", regex=False).replace(
            {"si": "1", "sí": "1", "yes": "1", "true": "1", "no": "0", "false": "0"})
        numeric = pd.to_numeric(normalized, errors="coerce")
        invalid = values.notna() & numeric.isna()
        conversions[column] = int(invalid.sum())
        if invalid.any() and column not in settings["numeric_columns"]:
            raise ValueError(f"Unconfigured nonnumeric predictor {column}: configure as categorical, numeric, or excluded")
        numeric = numeric.replace([np.inf, -np.inf], np.nan)
        if column in settings["nonnegative_columns"]:
            numeric = numeric.mask(numeric.lt(0))
        encoded[column] = numeric
    # Retain the recency measurement in the full audit export, not as a predictor.
    predictor_history = history.drop(columns="prev_infec_dias_desde_ultima")
    predictors = pd.concat([pd.DataFrame(encoded, index=frame.index), predictor_drugs, predictor_microbiology, predictor_history], axis=1)
    if "saturacion_po2" in predictors:
        saturation = predictors["saturacion_po2"]
        saturation = saturation.where(~saturation.between(0, 1), saturation * 100)
        predictors["saturacion_po2"] = saturation.where(saturation.between(0, 100))
    if "edad" in predictors:
        predictors["edad"] = predictors["edad"].where(predictors["edad"].between(0, 120))
    admission, admission_audit = admission_history_features(predictors, settings)
    audit.update(admission_audit)
    liver = hepatopathy_features(predictors)
    audit["missing_values_assumed_absent"] = {
        column: int(predictors[column].isna().sum()) if column in predictors else len(predictors)
        for column in HEPATOPATHY_SOURCE_COLUMNS
    }
    for column in HEPATOPATHY_SOURCE_COLUMNS:
        predictors[column] = liver[column]
        full[column] = liver[column]

    focus = frame.get("foco", pd.Series(np.nan, index=frame.index)).map(
        lambda value: slug(value) if pd.notna(value) else "")
    explicit_unknown = focus.isin(["desconocido", "desconocida", "foco_desconocido", "unknown"])
    missing_focus = focus.isin(["", "missing", "no_consta", "no_disponible"])
    fever = predictors.get("fiebre", pd.Series(np.nan, index=frame.index)).eq(1)
    unknown_focus = pd.Series(0.0, index=frame.index).mask(missing_focus)
    unknown_focus.loc[explicit_unknown | (missing_focus & fever)] = 1.0
    focus_columns = [c for c in predictors if c.startswith("foco__") or c == "foco_other"]
    predictors.loc[unknown_focus.eq(1), focus_columns] = 0.0
    # Include the same mutually exclusive indicators in the full export.
    full = full.drop(columns=focus_columns, errors="ignore")
    full = pd.concat([full, predictors[focus_columns]], axis=1)

    # Replace stale upstream flags in both exports with the same derived value.
    predictors = predictors.drop(columns="foco_desconocido", errors="ignore")
    full = full.drop(columns="foco_desconocido", errors="ignore")
    audit["focus_grouping"] = {"main_categories": main_focus, "other_column": "foco_other"}
    audit["unknown_focus_policy"] = "1 for explicit unknown focus or fever=1 with missing focus; 0 for a known focus; otherwise missing. When unknown focus=1 all named focus indicators=0."
    audit["unknown_focus_from_fever_rows"] = int((missing_focus & fever).sum())
    audit["cancer_feature"] = {
        "source_columns": [c for c in settings["clinical_features"].get("cancer_columns", CANCER_SOURCE_COLUMNS) if c in predictors],
        "rule": "Any source=1 gives 1; all available sources=0 gives 0; otherwise missing. Sources absent from the schema are ignored.",
    }
    clinical_options = settings["clinical_features"]
    audit["missing_clinical_source_columns"] = sorted({
        rule["column"] for name, rule in clinical_options["binary_rules"].items()
        if name != "cancer_yes_no" and rule["column"] not in predictors
    } | (set(clinical_options["device_columns"]) - set(predictors)))
    clinical = clinical_features(predictors, settings)
    clinical["cancer_yes_no"] = cancer_indicator(
        predictors,
        settings["clinical_features"].get("cancer_columns", CANCER_SOURCE_COLUMNS),
    )
    clinical["foco_desconocido"] = unknown_focus
    clinical["hepatopatia_yes_no"] = liver["hepatopatia_yes_no"]
    clinical = pd.concat([clinical, admission], axis=1)
    predictors = pd.concat([predictors, clinical], axis=1)
    full = pd.concat([full, clinical], axis=1)
    # Keep the same CBC indices and current-hemoculture Gram flags as the
    # SQLite path. Raw microorganism text is used here before it is excluded.
    # Import lazily to avoid a module cycle: preprocess_pipeline imports the
    # CSV-specific organism resolver, while this path reuses its shared flags.
    try:
        from preprocess_pipeline import add_derived_features
    except ImportError:
        from .preprocess_pipeline import add_derived_features
    derived = add_derived_features(pd.concat([predictors, frame], axis=1), config)
    derived_columns = ["NLR", "PLR", "SII", "GNB_infection", "nonGNB_infection"]
    predictors = pd.concat([predictors, derived[derived_columns]], axis=1)
    full = pd.concat([full, derived[derived_columns]], axis=1)
    # Explicitly document the two binary source mappings used in clinical review.
    binary_encoding_audit = {}
    for column in ("inmunosupresion", "sonda_urinaria"):
        if column in predictors:
            values = predictors[column]
            binary_encoding_audit[column] = {
                "source_values": {str(k): int(v) for k, v in frame[column].value_counts(dropna=False).items()} if column in frame else {},
                "encoded_counts": {str(k): int(v) for k, v in values.value_counts(dropna=False).items()},
                "meaning": "1=yes/true; 0=no/false; missing remains missing",
            }
    audit["binary_clinical_encoding"] = binary_encoding_audit
    # Includes admission windows added after the main history summaries.
    for table in [predictors, full]:
        columns = [c for c in table if c.startswith("prev_") and not c.endswith("_dias") and "_dias_desde_" not in c]
        table.loc[no_ryc_history, columns] = table.loc[no_ryc_history, columns].fillna(0)
    audit["ryc_no_previous_history"]["zero_columns"] = sorted(c for c in predictors if c.startswith("prev_"))
    if predictors.columns.duplicated().any():
        raise ValueError("Encoded feature name collision")
    if set(predictors) & set(targets):
        raise ValueError("Predictor/target overlap")
    if any(is_repeated_source(c) for c in predictors):
        raise ValueError("Raw numbered source slot survived predictor filtering")
    filtered = pd.concat([predictors, targets], axis=1)
    if not all(pd.api.types.is_numeric_dtype(dtype) for dtype in filtered.dtypes):
        raise ValueError("Training dataset contains nonnumeric columns")
    # Retain episode identifiers for tracing cases, outside the predictor matrix.
    identifier_columns = ["hospital", "fecha_ingreso", "record_id", "fecha_hemocultivo", "episode_id"]
    filtered = pd.concat([frame[identifier_columns], filtered], axis=1)
    identifiers = frame[list(dict.fromkeys(["episode_id", *keys, *[c for c in ["centro", "hospital_id"] if c in frame]]))].copy()
    identifiers.insert(0, "row_number", np.arange(len(frame)))
    identifiers["patient_group"] = frame["hospital"] + ":" + frame["record_id"]
    generated = list(dict.fromkeys([*predictor_drugs, *predictor_microbiology, *predictor_history, *clinical,
                                   "NLR", "PLR", "SII", "GNB_infection", "nonGNB_infection",
                                   *[c for c in encoded if c not in frame]]))
    binary = [c for c in generated if c in predictors and not c.endswith(("_slots", "_dias", "_counts")) and
              c not in {"prev_infec_num_slots", "carga_dispositivos", "prev_infec_dias_desde_ultima", "prev_antib_dias_desde_ultimo", "prev_antib_num_exposiciones", "prev_antib_num_familias"}]
    audit.update({
        "generated_feature_count": len(generated), "source_columns_removed_count": len(excluded),
        "generated_binary_prevalence": {c: {"positive_rows": int(predictors[c].eq(1).sum()),
            "observed_rows": int(predictors[c].notna().sum()),
            "prevalence": float(predictors[c].mean()) if predictors[c].notna().any() else None} for c in binary},
        "unique_episode_ids": int(frame.episode_id.nunique()),
        "output_rows": len(filtered), "predictor_count": len(predictors.columns),
        "excluded_raw_columns": excluded,
        "numeric_values_coerced_to_missing": {column: count for column, count in conversions.items() if count},
        "all_missing_predictors": predictors.columns[predictors.isna().all()].tolist(),
        "constant_observed_predictors": predictors.columns[predictors.nunique() <= 1].tolist(),
        "target_counts": {column: {str(value): int(count) for value, count in targets[column].value_counts(dropna=False).items()} for column in targets},
        "antibiotic_policy": "Binary documented prior exposure: missing histories remain NaN. Undated previous records retained and audited; known same-day/future starts excluded. Duration excludes courses ending on/after culture.",
        "missing_value_policy": "Missing feature values remain NaN except hepatopathy severity flags (missing=0), resistance with observed organism/phenotype evidence (no detection=0) and consciousness (missing=0) and the explicit RYC absent-history zero rule; no general missing-to-zero imputation. Categorical encodings propagate missingness; foco_desconocido explicitly captures unknown focus or fever with missing focus. Imputation/scaling/selection belongs inside training folds.",
        "previous_focus_policy": "No prev_foco_* variables are generated: especimen_previo_* describes specimen type, not previous infection focus.",
    })
    for key in ["rows_with_unknown_antibiotic_family_mapping", "rows_with_unclassified_previous_antibiotic", "rows_with_unclassified_previous_infection"]:
        audit[key + "_count"] = len(audit[key])
        audit[key + "_episode_ids"] = frame.loc[audit[key], "episode_id"].tolist()
    schema = {"predictor_columns": predictors.columns.tolist(), "target_columns": targets.columns.tolist(), "categorical_levels": categories,
              "identifier_columns": identifier_columns,
              "row_id_column": "episode_id",
              "episode_id_keys": ["record_id", "fecha_ingreso", "fecha_hemocultivo", "hospital"],
              "group_file": f"{output_path.stem}_identifiers.csv", "config": config, "domain_config": domain,
              "antimicrobial_drug_family_map": audit["antimicrobial_drug_family_map"],
              "antimicrobial_drug_group_map": audit["antimicrobial_drug_group_map"],
              "engineered_feature_definitions": microbiology_audit["engineered_feature_definitions"],
              "microbiology_availability_assumption": microbiology_audit["microbiology_availability_assumption"],
              "microbiology_evidence_policy": microbiology_audit["microbiology_evidence_policy"]}
    outcome_columns = [c for c in frame if c in {"microorganismo", "microorganismo_recoded", "microorganismo_clinical_rule_status", "fenotipo_resistencia", "hemo_positivo_si_no"} or c.startswith("resultado_antibiograma_hemocultivo")]
    outcomes = pd.concat([identifiers[["episode_id"]], targets, frame[outcome_columns]], axis=1)
    schema.update({"metadata_columns": identifiers.columns.tolist(), "outcome_columns": outcomes.columns.drop("episode_id").tolist(),
                   "outcomes_file": f"{output_path.stem}_outcomes.csv", "generated_predictor_columns": generated,
                   "clinical_rules": settings.get("clinical_features", {}),
                   "history_policy": audit["antibiotic_policy"],
                   "audit_only_feature_columns": ["prev_infec_dias_desde_ultima"],
                   "recency_policy": "Days since last infection is retained only in the full audit CSV, excluded from filtered predictors, and used to derive inclusive 1-30/1-90 day windows. Days measure latest valid prior date and remain missing without a valid date. No missingness indicators are generated. Window positives use dated evidence; uncertain negatives remain missing.",
                   "admission_history_policy": audit["admission_history_policy"],
                   "missing_as_zero_columns": list(HEPATOPATHY_SOURCE_COLUMNS)})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    trace_path = output_path.with_name(f"{output_path.stem}_microbiology_audit.csv")
    microbiology_trace.to_csv(trace_path, index=False)
    audit["microbiology_trace"] = {
        "file": trace_path.name, "records": len(microbiology_trace),
        "phenotype_alias_records": int(microbiology_trace.phenotype_alias_applied.sum()),
        "rules": settings.get("microbiology", {}),
        "feature_naming_policy": "Final feature names are assigned directly by the microbiology builder.",
        "policy": "One row per episode and source slot, including missing and timing-excluded slots. Raw values precede whitespace/missing normalization. Labels describe mappings, not necessarily predictor contributions; inspect timing and context eligibility. Row numbers are zero-based CSV data-record positions. Raw values originate in the merged CSV, not the upstream workbooks.",
    }
    pd.DataFrame.from_dict(audit["generated_binary_prevalence"], orient="index").rename_axis("feature").to_csv(
        output_path.with_name(f"{output_path.stem}_binary_prevalence.csv"))
    outcomes.to_csv(output_path.with_name(f"{output_path.stem}_outcomes.csv"), index=False)
    full.to_csv(output_path, index=False)
    filtered.to_csv(output_path.with_name(f"{output_path.stem}_filtered.csv"), index=False)
    # Keep the same optional admission-area exports as the SQLite pipeline.
    # Import lazily to avoid a module-level circular import.
    from preprocess_pipeline import export_admission_stratified_outputs
    export_admission_stratified_outputs(
        serializable=full,
        filtered=filtered,
        output_path=output_path,
        config=config,
    )
    identifiers.to_csv(output_path.with_name(f"{output_path.stem}_identifiers.csv"), index=False)
    for name, contents in [("schema", schema), ("audit", audit)]:
        output_path.with_name(f"{output_path.stem}_{name}.json").write_text(json.dumps(contents, indent=2, ensure_ascii=False), encoding="utf-8")
    return frame, full, filtered, audit
