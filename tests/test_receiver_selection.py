from phasenav_telescope_v5.reconstruction.selection import (
    RECEIVER,
    STATUS,
    TRANSMITTED_CODE_PATH,
    estimate_joint_source_amplitudes,
    joint_source_design,
    polynomial_nuisance_basis,
    receiver_selection_contract,
)


def test_receiver_selection_points_to_joint_v12_without_changing_legacy_default():
    contract = receiver_selection_contract()
    assert STATUS == "PREFERRED_CANDIDATE_PENDING_FULL_REGRESSION"
    assert RECEIVER == "V12_JOINT_SOURCE_NUISANCE_RECONSTRUCTION"
    assert TRANSMITTED_CODE_PATH == "V3_UNIFIED_MODULATION_WITH_V13_FACTOR_PRESERVING_ANALYSIS"
    assert contract["legacy_default_changed"] is False
    assert contract["fresh_holdout_status"] == "V12_FRESH_HOLDOUT_PASS"
    assert contract["repository_regression"] == "UNKNOWN_NOT_EXECUTED"


def test_receiver_selection_exports_existing_joint_solver_surface():
    assert callable(estimate_joint_source_amplitudes)
    assert callable(joint_source_design)
    assert callable(polynomial_nuisance_basis)


def test_receiver_selection_preserves_fail_closed_experimental_lineage():
    lineage = receiver_selection_contract()["experimental_lineage"]
    assert lineage["V14"].startswith("FAIL_CLOSED")
    assert lineage["V15"].startswith("FAIL_CLOSED")
    assert lineage["V16"].startswith("FAIL_CLOSED")
    assert lineage["V17_DIAGONAL_WEIGHTING"].startswith("REJECTED")
