"""Canonical selection contract for the strongest current receiver candidate.

This module is deliberately metadata-only: importing it does not replace the
legacy runtime receiver.  Callers must opt in to the preferred candidate until
full repository regression and the applicable promotion gates are satisfied.
"""
from __future__ import annotations

from .joint import (
    estimate_joint_source_amplitudes,
    joint_source_design,
    polynomial_nuisance_basis,
)

SCHEMA = "PHASENAV_TELESCOPE_CURRENT_RECEIVER_CANDIDATE_V1"
STATUS = "PREFERRED_CANDIDATE_PENDING_FULL_REGRESSION"
TRANSMITTED_CODE_PATH = "V3_UNIFIED_MODULATION_WITH_V13_FACTOR_PRESERVING_ANALYSIS"
RECEIVER = "V12_JOINT_SOURCE_NUISANCE_RECONSTRUCTION"


def receiver_selection_contract() -> dict:
    return {
        "schema": SCHEMA,
        "status": STATUS,
        "transmitted_code_path": TRANSMITTED_CODE_PATH,
        "receiver": RECEIVER,
        "legacy_default_changed": False,
        "fresh_holdout_status": "V12_FRESH_HOLDOUT_PASS",
        "repository_regression": "UNKNOWN_NOT_EXECUTED",
        "experimental_lineage": {
            "V14": "FAIL_CLOSED_RAW_CODE_SEPARABILITY_GATE",
            "V15": "FAIL_CLOSED_FRESH_NULL_AND_SEED_WIN_GATES",
            "V16": "FAIL_CLOSED_STRESS_NULL_NONREGRESSION_GATE",
            "V17_DIAGONAL_WEIGHTING": "REJECTED_PRE_PREREGISTRATION",
        },
    }


__all__ = [
    "SCHEMA",
    "STATUS",
    "TRANSMITTED_CODE_PATH",
    "RECEIVER",
    "receiver_selection_contract",
    "estimate_joint_source_amplitudes",
    "joint_source_design",
    "polynomial_nuisance_basis",
]
