"""Dataset loading, cohort filtering and predictor-name safeguards."""
from __future__ import annotations

import fnmatch
import re
import unicodedata

import pandas as pd


def exclude_target_like_features(predictors, targets, forbidden=(), patterns=()):
    """Drop outcomes, identifiers and explicitly forbidden predictors by name."""
    def normalized(name):
        return re.sub(
            r"[^a-z0-9]+", "_",
            unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower(),
        ).strip("_")

    protected = {normalized(column) for column in [*targets, *forbidden]}
    tokens = re.compile(
        r"(?:^|_)(?:mortalidad|mortality|death|dead|deceased|exitus|target|outcome|label|survival|fallecimiento|defuncion)(?:_|$)"
    )
    dropped, kept = {}, []
    for column in predictors:
        name = normalized(column)
        reason = None
        if name in protected or any(name.startswith(token + "_") for token in protected):
            reason = "target/forbidden column or derivative"
        elif tokens.search(name) or re.search(r"(?:^|_)(?:early|late)_(?:14|30)(?:_|$)", name):
            reason = "outcome-like name"
        elif name.startswith(("fecha_", "date_", "record_id", "patient_group", "episode_id")):
            reason = "identifier/date"
        elif any(fnmatch.fnmatchcase(column.lower(), pattern.lower()) for pattern in patterns):
            reason = "configured exclusion pattern"
        if reason:
            dropped[column] = reason
        else:
            kept.append(column)
    return kept, dropped


def load_dataset(cfg):
    group_columns = cfg["group_columns"]
    if not group_columns:
        raise ValueError("Configure group_columns with the patient identifier column(s) in the benchmark CSV")
    data = pd.read_csv(
        cfg["data"], dtype={c: str for c in [*group_columns, "record_id", "episode_id"]}, low_memory=False
    )
    from bacthecom.episode_identity import EPISODE_KEYS, add_episode_id

    if "episode_id" in data or set(EPISODE_KEYS).issubset(data.columns):
        data = add_episode_id(data, required=True)
    if any(column not in data for column in group_columns):
        raise ValueError("Configure group_columns with the patient identifier column(s) in the benchmark CSV")
    if data[group_columns].isna().any().any():
        raise ValueError("Missing patient identifiers")
    groups = pd.Series(pd.factorize(pd.MultiIndex.from_frame(data[group_columns]))[0], index=data.index)
    targets = {run["target"]: run["benchmark"]["target"]["task_type"] for run in cfg["runs"]}
    for target, task_type in targets.items():
        values = pd.to_numeric(data[target], errors="raise")
        if task_type == "binary" and not values.dropna().isin([0, 1]).all():
            raise ValueError(f"Non-binary target: {target}")
        data[target] = values
    return data, data.copy(), groups


def hospital_column(settings):
    """Resolve the benchmark hospital column, including legacy centro configs."""
    data = settings.get("data", {})
    return data.get("hospital_column") or data.get("centro_column") or "hospital"


def population_mask(data, run):
    """Select the same hospital population used for training and prediction."""
    settings = run["benchmark"]
    hospital = settings["hospital"]
    column = hospital_column(settings)
    if isinstance(hospital, (list, tuple, set)):
        wanted = {str(value).strip().casefold() for value in hospital}
        if column not in data:
            raise ValueError(f"Hospital cohort requires input column {column!r}")
        return data[column].astype(str).str.strip().str.casefold().isin(wanted)
    if str(hospital).casefold() == "all":
        return pd.Series(True, index=data.index)
    if column not in data:
        raise ValueError(f"Hospital-specific run requires input column {column!r}")
    return data[column].astype(str).str.casefold().eq(str(hospital).casefold())


def filter_population(data, X, groups, run):
    mask = population_mask(data, run)
    if not mask.any():
        raise ValueError(f"Empty hospital cohort: {run['benchmark']['hospital']}")
    return data.loc[mask], X.loc[mask], groups.loc[mask]
