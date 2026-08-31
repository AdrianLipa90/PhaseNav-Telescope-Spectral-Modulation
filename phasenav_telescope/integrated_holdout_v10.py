from __future__ import annotations

import numpy as np

from .conjugate_zeta_v9 import (
    conjugation_covariance_residual,
    unified_operator_field_conjugate_zeta_v9,
)
from .core import SpectralInputError
from .half_duality_v8a import interleaved_pairs, shifted_nearest_pairs
from .instrument import simulate_instrument
from .multi_exposure_holdout_v8a import calibrated_noise_aware_pair_defect
from .pairwise_variance_v8b import calibrate_profile_variance_scale_pairwise
from .robustness_v8a import RATIO_THRESHOLD, WIN_FRACTION_THRESHOLD, _profiles, summarize

SCHEMA = "PHASENAV_TELESCOPE_INTEGRATED_HOLDOUT_V10"
CALIBRATION_SEEDS_V10 = (2411, 2503, 2609, 2707, 2801)
HOLDOUT_SEEDS_V10 = (2903, 3001, 3109, 3203, 3301)
COVARIANCE_RESIDUAL_MAX = 1e-12


def covariance_probe_points() -> np.ndarray:
    return np.asarray([0.2 + 3.4j, 0.5 + 17.2j, 0.8 - 9.1j, 1.2 + 2.3j], dtype=np.complex128)


def integrated_holdout_axis(
    n_sources: int = 8,
    n_frames: int = 128,
    *,
    calibration_seeds=CALIBRATION_SEEDS_V10,
    holdout_seeds=HOLDOUT_SEEDS_V10,
) -> dict:
    cal_seeds = tuple(int(x) for x in calibration_seeds)
    hold_seeds = tuple(int(x) for x in holdout_seeds)
    if set(cal_seeds) & set(hold_seeds):
        raise SpectralInputError("V10 calibration and holdout seeds must be disjoint")
    if len(cal_seeds) != 5 or len(hold_seeds) != 5:
        raise SpectralInputError("V10 preregistration requires five calibration and five holdout seeds")

    field = unified_operator_field_conjugate_zeta_v9(n_sources, n_frames)
    rows = []
    per_profile = {}
    calibrations = {}

    for profile_name, profile in _profiles().items():
        cal = calibrate_profile_variance_scale_pairwise(field, profile, seeds=cal_seeds)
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
                cint_values.append(calibrated_noise_aware_pair_defect(
                    observed, profile, cal["alpha"], interleaved_pairs(), bad_pixel_mask=bad
                ))
                cshift_values.append(calibrated_noise_aware_pair_defect(
                    observed, profile, cal["alpha"], shifted_nearest_pairs(), bad_pixel_mask=bad
                ))
            cint = float(np.mean(cint_values))
            cshift = float(np.mean(cshift_values))
            if cshift <= 0.0:
                raise SpectralInputError("V10 shifted-nearest defect must be positive")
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

    return {
        "axis": "integrated_v9_v8b_holdout_v10",
        "calibration_seeds": list(cal_seeds),
        "holdout_seeds": list(hold_seeds),
        "calibrations": calibrations,
        "covariance_relative_residual": conjugation_covariance_residual(covariance_probe_points()),
        "rows": rows,
        "per_profile": per_profile,
        "summary": summarize(rows),
    }


def integrated_holdout_packet() -> dict:
    axis = integrated_holdout_axis()
    global_pass = bool(
        axis["summary"]["win_fraction"] >= WIN_FRACTION_THRESHOLD
        and axis["summary"]["median_ratio"] < RATIO_THRESHOLD
    )
    profiles_pass = all(
        p["win_fraction"] >= WIN_FRACTION_THRESHOLD and p["median_ratio"] < RATIO_THRESHOLD
        for p in axis["per_profile"].values()
    )
    covariance_pass = axis["covariance_relative_residual"] <= COVARIANCE_RESIDUAL_MAX
    passed = bool(global_pass and profiles_pass and covariance_pass)
    return {
        "schema": SCHEMA,
        "status": "V10_FRESH_HOLDOUT_PASS" if passed else "V10_FRESH_HOLDOUT_FAIL_CLOSED",
        "promotion_status": "CANDIDATE_NOT_PROMOTED",
        "preregistration": "PHASENAV_TELESCOPE_V10_PREREG.json",
        "frozen_criteria": {
            "global_win_fraction_min": WIN_FRACTION_THRESHOLD,
            "global_median_ratio_max_exclusive": RATIO_THRESHOLD,
            "every_profile_win_fraction_min": WIN_FRACTION_THRESHOLD,
            "every_profile_median_ratio_max_exclusive": RATIO_THRESHOLD,
            "conjugation_covariance_relative_residual_max": COVARIANCE_RESIDUAL_MAX,
        },
        "axis": axis,
        "claim_boundary": "Prospective synthetic integration test of merged V9 and V8-B mechanisms; not laboratory, telescope, analytic-zeta, or independent validation.",
    }
