from __future__ import annotations

import numpy as np

from .core import SpectralInputError
from .conjugate_zeta_v9 import (
    conjugation_covariance_residual,
    unified_operator_field_conjugate_zeta_v9,
)
from .half_duality_v8a import interleaved_pairs, shifted_nearest_pairs
from .instrument import simulate_instrument
from .multi_exposure_holdout_v8a import (
    calibrate_profile_variance_scale,
    calibrated_noise_aware_pair_defect,
)
from .robustness_v8a import WIN_FRACTION_THRESHOLD, RATIO_THRESHOLD, summarize, _profiles

SCHEMA = "PHASENAV_TELESCOPE_CONJUGATE_ZETA_HOLDOUT_V9"
CALIBRATION_SEEDS_V9 = (1409, 1511, 1601, 1709, 1801)
HOLDOUT_SEEDS_V9 = (1901, 2003, 2111, 2203, 2309)
COVARIANCE_RESIDUAL_MAX = 1e-12


def covariance_probe_points() -> np.ndarray:
    return np.asarray(
        [0.2 + 3.4j, 0.5 + 17.2j, 0.8 - 9.1j, 1.2 + 2.3j],
        dtype=np.complex128,
    )


def conjugate_zeta_fresh_holdout_axis(
    n_sources: int = 8,
    n_frames: int = 128,
    *,
    calibration_seeds=CALIBRATION_SEEDS_V9,
    holdout_seeds=HOLDOUT_SEEDS_V9,
) -> dict:
    cal_seeds = tuple(int(x) for x in calibration_seeds)
    hold_seeds = tuple(int(x) for x in holdout_seeds)
    if set(cal_seeds) & set(hold_seeds):
        raise SpectralInputError("V9 calibration and holdout seeds must be disjoint")
    if len(cal_seeds) != 5 or len(hold_seeds) != 5:
        raise SpectralInputError("V9 preregistration requires exactly five calibration and five holdout seeds")

    field = unified_operator_field_conjugate_zeta_v9(n_sources, n_frames)
    rows = []
    per_profile = {}
    calibrations = {}

    for profile_name, profile in _profiles().items():
        cal = calibrate_profile_variance_scale(field, profile, seeds=cal_seeds)
        calibrations[profile_name] = cal
        profile_rows = []
        for source_index in range(n_sources):
            cint_values = []
            cshift_values = []
            for seed in hold_seeds:
                observed, meta = simulate_instrument(
                    np.abs(field[source_index]),
                    seed=seed + 1000 * source_index,
                    profile=profile,
                )
                bad = meta["bad_pixel_mask"]
                cint_values.append(
                    calibrated_noise_aware_pair_defect(
                        observed,
                        profile,
                        cal["alpha"],
                        interleaved_pairs(),
                        bad_pixel_mask=bad,
                    )
                )
                cshift_values.append(
                    calibrated_noise_aware_pair_defect(
                        observed,
                        profile,
                        cal["alpha"],
                        shifted_nearest_pairs(),
                        bad_pixel_mask=bad,
                    )
                )
            cint = float(np.mean(cint_values))
            cshift = float(np.mean(cshift_values))
            if cshift <= 0.0:
                raise SpectralInputError("V9 shifted-nearest holdout defect must be positive")
            ratio = float(cint / cshift)
            row = {
                "profile": profile_name,
                "source_index": int(source_index),
                "n_exposures": len(hold_seeds),
                "interleaved": cint,
                "shifted_nearest": cshift,
                "ratio": ratio,
                "win": bool(ratio < RATIO_THRESHOLD),
            }
            rows.append(row)
            profile_rows.append(row)
        per_profile[profile_name] = summarize(profile_rows)

    covariance_residual = conjugation_covariance_residual(covariance_probe_points())
    return {
        "axis": "fresh_conjugate_symmetric_zeta_holdout_v9",
        "calibration_seeds": list(cal_seeds),
        "holdout_seeds": list(hold_seeds),
        "calibrations": calibrations,
        "covariance_relative_residual": float(covariance_residual),
        "rows": rows,
        "per_profile": per_profile,
        "summary": summarize(rows),
    }


def conjugate_zeta_holdout_packet() -> dict:
    axis = conjugate_zeta_fresh_holdout_axis()
    summary = axis["summary"]
    covariance_pass = bool(axis["covariance_relative_residual"] <= COVARIANCE_RESIDUAL_MAX)
    performance_pass = bool(
        summary["win_fraction"] >= WIN_FRACTION_THRESHOLD
        and summary["median_ratio"] < RATIO_THRESHOLD
    )
    passed = bool(covariance_pass and performance_pass)
    return {
        "schema": SCHEMA,
        "status": "V9_FRESH_HOLDOUT_PASS" if passed else "V9_FRESH_HOLDOUT_FAIL_CLOSED",
        "promotion_status": "CANDIDATE_NOT_PROMOTED",
        "shift_reveal_gate": "OPEN" if passed else "NOT_OPEN",
        "preregistration": "PHASENAV_TELESCOPE_CONJUGATE_ZETA_PREREG_V9.json",
        "historical_v8a_holdout_used_for_promotion": False,
        "v7_shift_labels_used": False,
        "frozen_criteria": {
            "win_fraction_min": WIN_FRACTION_THRESHOLD,
            "median_ratio_max_exclusive": RATIO_THRESHOLD,
            "conjugation_covariance_relative_residual_max": COVARIANCE_RESIDUAL_MAX,
        },
        "axis": axis,
        "claim_boundary": "The V9 gate is a fresh synthetic holdout of a finite conjugate-closed zeta surrogate. It is not laboratory, telescope, analytic-zeta, or independently replicated validation.",
    }
