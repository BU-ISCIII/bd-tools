from pathlib import PurePath

from mepram.schema import (
    Scope,
    canonical_scope,
    canonical_manifest_role,
    canonical_stage_path,
    canonical_target_role,
    component_for_scope,
    display_name,
)


def test_historical_scopes_normalize_to_canonical_names():
    assert canonical_scope("gate") == Scope.INFECTION_GATE.value
    assert canonical_scope("etiology_subtype") == Scope.ETIOLOGY_ENDPOINT.value
    assert canonical_scope("resistance_subtype") == Scope.RESISTANCE_ENDPOINT.value


def test_raw_targets_map_to_semantic_roles_without_renaming_columns():
    assert canonical_target_role("infected_yes_no_wother_cultures") == "infection_gate"
    assert canonical_target_role("resultado_inf_gnball_binary") == "etiology_gnb_all"
    assert canonical_target_role("resistente_cefalosporina") == "resistance_cephalosporin"


def test_scope_ownership_and_publication_labels_are_stable():
    assert component_for_scope("gate") == "resistance"
    assert display_name("etiology_subtype") == "GNB vs non-GNB"


def test_legacy_stage_paths_are_normalized_for_reporting_only():
    path = canonical_stage_path(PurePath("runs/01-resistance_subtype/stage2/target_x"))
    assert path == "runs/01-resistance_subtype/endpoint/target_x"


def test_manifest_roles_and_evaluation_semantics_are_stable():
    from mepram.schema import evaluation_type

    assert canonical_manifest_role("gate") == "infection_gate"
    assert canonical_manifest_role("resistance_subtype") == "resistance_cephalosporin"
    assert evaluation_type("resistance_subtype") == "conditional_endpoint"
    assert evaluation_type("resistance_cascade_full") == "full_cascade"
