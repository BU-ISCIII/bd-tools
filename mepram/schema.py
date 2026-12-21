"""Canonical MEPRAM naming and artifact-layout vocabulary.

Raw clinical target columns are deliberately not renamed by this module. They
are part of the analytical-data contract.  This module provides stable
semantic names for code, reports, manifests and future artifact directories,
while accepting the historical names used by existing trained runs.
"""

from __future__ import annotations

from enum import Enum
from pathlib import PurePath


SCHEMA_VERSION = "1.0"


class Component(str, Enum):
    """Top-level clinical prediction module."""

    SEPSIS = "sepsis"
    ETIOLOGY = "etiology"
    RESISTANCE = "resistance"


class Scope(str, Enum):
    """Canonical fitted-model/report scope."""

    SEPSIS = "sepsis"
    INFECTION_GATE = "infection_gate"
    ETIOLOGY_ENDPOINT = "etiology_endpoint"
    RESISTANCE_ENDPOINT = "resistance_endpoint"
    RESISTANCE_CASCADE = "resistance_cascade"


class TargetRole(str, Enum):
    """Semantic role of a raw target column."""

    SEPSIS = "sepsis"
    INFECTION_GATE = "infection_gate"
    ETIOLOGY_GNB_SELECTED = "etiology_gnb_selected"
    ETIOLOGY_GNB_ALL = "etiology_gnb_all"
    RESISTANCE_CEPHALOSPORIN = "resistance_cephalosporin"
    UNKNOWN = "unknown"


# These are manifest/report roles, not raw clinical column names.  They are
# kept separate because one infection-gate model can route more than one
# endpoint.
ROLE_ALIASES = {
    "sepsis": TargetRole.SEPSIS.value,
    "gate": TargetRole.INFECTION_GATE.value,
    "infection_gate": TargetRole.INFECTION_GATE.value,
    "etiology_subtype": TargetRole.ETIOLOGY_GNB_SELECTED.value,
    "etiology_endpoint": TargetRole.ETIOLOGY_GNB_SELECTED.value,
    "resistance_subtype": TargetRole.RESISTANCE_CEPHALOSPORIN.value,
    "resistance_endpoint": TargetRole.RESISTANCE_CEPHALOSPORIN.value,
}


# Historical code roles and report scopes accepted at input boundaries.
SCOPE_ALIASES = {
    "sepsis": Scope.SEPSIS.value,
    "level1_sepsis": Scope.SEPSIS.value,
    "gate": Scope.INFECTION_GATE.value,
    "stage1_gate": Scope.INFECTION_GATE.value,
    "infection_gate": Scope.INFECTION_GATE.value,
    "etiology_subtype": Scope.ETIOLOGY_ENDPOINT.value,
    "etiology_endpoint": Scope.ETIOLOGY_ENDPOINT.value,
    "level2_etiology": Scope.ETIOLOGY_ENDPOINT.value,
    "resistance_subtype": Scope.RESISTANCE_ENDPOINT.value,
    "resistance_endpoint": Scope.RESISTANCE_ENDPOINT.value,
    "level3_resistance": Scope.RESISTANCE_ENDPOINT.value,
    "level3_cefalosporina": Scope.RESISTANCE_ENDPOINT.value,
    "resistance_cascade": Scope.RESISTANCE_CASCADE.value,
    "resistance_cascade_full": Scope.RESISTANCE_CASCADE.value,
}

TARGET_ROLE_ALIASES = {
    "sepsis": TargetRole.SEPSIS.value,
    "infected_yes_no": TargetRole.INFECTION_GATE.value,
    "infected_yes_no_wother_cultures": TargetRole.INFECTION_GATE.value,
    "resultado_hemo_gnbselected_binary": TargetRole.ETIOLOGY_GNB_SELECTED.value,
    "resultado_inf_gnbselected_binary": TargetRole.ETIOLOGY_GNB_SELECTED.value,
    "resultado_hemo_gnb_all_binary": TargetRole.ETIOLOGY_GNB_ALL.value,
    "resultado_hemo_gnball_binary": TargetRole.ETIOLOGY_GNB_ALL.value,
    "resultado_inf_gnball_binary": TargetRole.ETIOLOGY_GNB_ALL.value,
    "resistente_cefalosporina": TargetRole.RESISTANCE_CEPHALOSPORIN.value,
}

COMPONENT_FOR_SCOPE = {
    Scope.SEPSIS.value: Component.SEPSIS.value,
    Scope.INFECTION_GATE.value: Component.RESISTANCE.value,
    Scope.ETIOLOGY_ENDPOINT.value: Component.ETIOLOGY.value,
    Scope.RESISTANCE_ENDPOINT.value: Component.RESISTANCE.value,
    Scope.RESISTANCE_CASCADE.value: Component.RESISTANCE.value,
}

DISPLAY_NAMES = {
    Scope.SEPSIS.value: "Sepsis",
    Scope.INFECTION_GATE.value: "Infection gate",
    Scope.ETIOLOGY_ENDPOINT.value: "GNB vs non-GNB",
    Scope.RESISTANCE_ENDPOINT.value: "Cefalosporin resistance",
    Scope.RESISTANCE_CASCADE.value: "Infection gate → cefalosporin resistance",
}


def canonical_scope(value: str | Scope) -> str:
    """Normalize a historical role/scope to the canonical scope name."""

    key = value.value if isinstance(value, Enum) else str(value)
    return SCOPE_ALIASES.get(key, key)


def canonical_target_role(value: str | TargetRole) -> str:
    """Return a semantic target role without changing the raw target column."""

    key = value.value if isinstance(value, Enum) else str(value)
    return TARGET_ROLE_ALIASES.get(key, TargetRole.UNKNOWN.value)


def canonical_manifest_role(value: str) -> str:
    """Normalize a selection-manifest role while retaining raw target columns."""

    key = str(value)
    return ROLE_ALIASES.get(key, key)


def evaluation_type(value: str | Scope) -> str:
    """Return the cohort semantics used by a comparison scope."""

    scope = canonical_scope(value)
    if scope == Scope.RESISTANCE_CASCADE.value:
        return "full_cascade"
    if scope == Scope.RESISTANCE_ENDPOINT.value:
        return "conditional_endpoint"
    if scope == Scope.ETIOLOGY_ENDPOINT.value:
        return "endpoint"
    return "component"


def component_for_scope(value: str | Scope) -> str:
    """Return the clinical component owning a canonical scope."""

    scope = canonical_scope(value)
    return COMPONENT_FOR_SCOPE.get(scope, "unknown")


def display_name(value: str | Scope) -> str:
    """Return the publication-facing label for a scope."""

    scope = canonical_scope(value)
    return DISPLAY_NAMES.get(scope, scope.replace("_", " ").title())


def canonical_stage_path(path: str | PurePath) -> str:
    """Normalize only the semantic stage segment of a historical path.

    This is intentionally a non-mutating helper for reports and manifests;
    existing directories remain readable and are not moved implicitly.
    """

    parts = list(PurePath(path).parts)
    normalized = []
    for part in parts:
        if part.startswith("level1_"):
            normalized.append(canonical_scope(part))
        elif part.startswith("level2_"):
            normalized.append(canonical_scope(part))
        elif part.startswith("level3_"):
            normalized.append(canonical_scope(part))
        elif part == "stage1":
            normalized.append("gate")
        elif part == "stage2":
            normalized.append("endpoint")
        else:
            normalized.append(part)
    return str(PurePath(*normalized))

