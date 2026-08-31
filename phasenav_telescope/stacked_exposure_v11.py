from __future__ import annotations

import numpy as np

from .conjugate_zeta_v9 import conjugation_covariance_residual, unified_operator_field_conjugate_zeta_v9
from .core import T36, SpectralInputError
from .half_duality_v8a import interleaved_pairs, shifted_nearest_pairs, validate_pairing
from .instrument import SpectrographProfile, simulate_instrument
from .multi_exposure_holdout_v8a import _predicted_channel_variance
from .noise_aware_pair_v8a import detector_noise_mixing_matrix, detector_noise_sigma
from .pairwise_variance_v8b import calibrate_profile_variance_scale_pairwise
from .robustness_v8a import RATIO_THRESHOLD, WIN_FRACTION_THRESHOLD, _profiles, summarize

SCHEMA = "PHASENAV_TELESCOPE_STACKED_EXPOSURE_V11"
CALIBRATION_SEEDS_V11 = (3407, 3503, 3607, 3701, 3803)
HOLDOUT_SEEDS_V11 = (3907, 4001, 4103, 4201, 4303, 4409, 4507, 4603, 4703, 4801, 4903, 5003, 5101, 5209, 5303)
COVARIANCE_RESIDUAL_MAX = 1e-12
_EPS = np.finfo(np.float64).tiny


def covariance_probe_points() -> np.ndarray:
    return np.asarray([0.2 + 3.4j, 0.5 + 17.2j, 0.8 - 9.1j, 1.2 + 2.3j], dtype=np.complex128)


def stacked_calibrated_noise_aware_pair_defect(
    exposures: np.ndarray,
    profile: SpectrographProfile,
    variance_scale: float,
    pairs=None,
    *,
    bad_masks: np.ndarray | None = None,
) -> float:
    """Apply the nonlinear pair statistic after linear repeated-exposure stacking.

    Independent exposures are averaged before log(abs(.)) is evaluated. For a pair
    with m valid exposures, the propagated covariance of the mean is
    alpha/m^2 times the sum of the single-exposure covariances.
    """
    y = np.asarray(exposures, dtype=np.float64)
    if y.ndim != 3 or y.shape[2] != T36 or not np.all(np.isfinite(y)):
        raise SpectralInputError("exposures must be finite with shape (exposures,frames,36)")
    alpha = float(variance_scale)
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise SpectralInputError("variance_scale must be positive and finite")
    p = validate_pairing(interleaved_pairs() if pairs is None else pairs)
    if bad_masks is None:
        bad = np.zeros((y.shape[0], T36), dtype=bool)
    else:
        bad = np.asarray(bad_masks, dtype=bool)
        if bad.shape != (y.shape[0], T36):
            raise SpectralInputError("bad_masks must have shape (exposures,36)")

    W = detector_noise_mixing_matrix(profile)
    sigmas = [detector_noise_sigma(y[i], profile) for i in range(y.shape[0])]
    scores = []

    for a, b in p:
        valid = [i for i in range(y.shape[0]) if not bad[i, a] and not bad[i, b]]
        if not valid:
            continue
        m = len(valid)
        mean_a = np.mean(np.stack([y[i, :, a] for i in valid], axis=0), axis=0)
        mean_b = np.mean(np.stack([y[i, :, b] for i in valid], axis=0), axis=0)

        wa, wb = W[a], W[b]
        var_a = np.zeros(y.shape[1], dtype=np.float64)
        var_b = np.zeros(y.shape[1], dtype=np.float64)
        cov_ab = np.zeros(y.shape[1], dtype=np.float64)
        for i in valid:
            sigma = sigmas[i]
            var_a += np.sum((wa[None, :] ** 2) * (sigma ** 2), axis=1)
            var_b += np.sum((wb[None, :] ** 2) * (sigma ** 2), axis=1)
            cov_ab += np.sum((wa * wb)[None, :] * (sigma ** 2), axis=1)
        scale = alpha / float(m * m)
        var_a *= scale
        var_b *= scale
        cov_ab *= scale

        amp_a = np.maximum(np.abs(mean_a), _EPS)
        amp_b = np.maximum(np.abs(mean_b), _EPS)
        h = np.log(amp_a / amp_b)
        var_h = np.maximum(
            var_a / (amp_a ** 2)
            + var_b / (amp_b ** 2)
            - 2.0 * cov_ab / (amp_a * amp_b),
            0.0,
        )
        debiased_energy = np.maximum(h * h - var_h, 0.0)
        reliability = 1.0 / (1.0 + var_h)
        denom = float(np.sum(reliability))
        if denom > 0.0:
            scores.append(float(np.sum(reliability * debiased_energy) / denom))

    if not scores:
        raise SpectralInputError("no valid complementary pairs remain after stacked masking")
    return float(np.mean(scores))


def stacked_exposure_holdout_axis(
    n_sources: int = 8,
    n_frames: int = 128,
    *,
    calibration_seeds=CALIBRATION_SEEDS_V11,
    holdout_seeds=HOLDOUT_SEEDS_V11,
) -> dict:
    cal_seeds = tuple(int(x) for x in calibration_seeds)
    hold_seeds = tuple(int(x) for x in holdout_seeds)
    if set(cal_seeds) & set(hold_seeds):
        raise SpectralInputError("V11 calibration and holdout seeds must be disjoint")
    if len(cal_seeds) != 5 or len(hold_seeds) != 15:
        raise SpectralInputError("V11 preregistration requires five calibration and fifteen holdout seeds")

    field = unified_operator_field_conjugate_zeta_v9(n_sources, n_frames)
    rows = []
    per_profile = {}
    calibrations = {}

    for profile_name, profile in _profiles().items():
        cal = calibrate_profile_variance_scale_pairwise(field, profile, seeds=cal_seeds)
        calibrations[profile_name] = cal
        profile_rows = []
        for source_index in range(n_sources):
            observations = []
            masks = []
            for seed in hold_seeds:
                observed, meta = simulate_instrument(
                    np.abs(field[source_index]),
                    seed=seed + 1000 * source_index,
                    profile=profile,
                )
                observations.append(observed)
                masks.append(np.asarray(meta["bad_pixel_mask"], dtype=bool))
            exposures = np.stack(observations, axis=0)
            bad_masks = np.stack(masks, axis=0)
            cint = stacked_calibrated_noise_aware_pair_defect(
                exposures, profile, cal["alpha"], interleaved_pairs(), bad_masks=bad_masks
            )
            cshift = stacked_calibrated_noise_aware_pair_defect(
                exposures, profile, cal["alpha"], shifted_nearest_pairs(), bad_masks=bad_masks
            )
            if cshift <= 0.0:
                raise SpectralInputError("V11 shifted-nearest defect must be positive")
            ratio = float(cint / cshift)
            row = {
                "profile": profile_name,
                "source_index": int(source_index),
                "n_exposures": len(hold_seeds),
                "interleaved": float(cint),
                "shifted_nearest": float(cshift),
                "ratio": ratio,
                "win": bool(ratio < RATIO_THRESHOLD),
            }
            rows.append(row)
            profile_rows.append(row)
        per_profile[profile_name] = summarize(profile_rows)

    return {
        "axis": "stacked_exposure_covariance_holdout_v11",
        "calibration_seeds": list(cal_seeds),
        "holdout_seeds": list(hold_seeds),
        "calibrations": calibrations,
        "covariance_relative_residual": conjugation_covariance_residual(covariance_probe_points()),
        "rows": rows,
        "per_profile": per_profile,
        "summary": summarize(rows),
    }


def stacked_exposure_packet() -> dict:
    axis = stacked_exposure_holdout_axis()
    covariance_pass = axis["covariance_relative_residual"] <= COVARIANCE_RESIDUAL_MAX
    global_pass = (
        axis["summary"]["win_fraction"] >= WIN_FRACTION_THRESHOLD
        and axis["summary"]["median_ratio"] < RATIO_THRESHOLD
    )
    profiles_pass = all(
        p["win_fraction"] >= WIN_FRACTION_THRESHOLD and p["median_ratio"] < RATIO_THRESHOLD
        for p in axis["per_profile"].values()
    )
    passed = bool(covariance_pass and global_pass and profiles_pass)
    return {
        "schema": SCHEMA,
        "status": "V11_FRESH_HOLDOUT_PASS" if passed else "V11_FRESH_HOLDOUT_FAIL_CLOSED",
        "promotion_status": "CANDIDATE_NOT_PROMOTED",
        "preregistration": "PHASENAV_TELESCOPE_V11_PREREG.json",
        "frozen_criteria": {
            "global_win_fraction_min": WIN_FRACTION_THRESHOLD,
            "global_median_ratio_max_exclusive": RATIO_THRESHOLD,
            "every_profile_win_fraction_min": WIN_FRACTION_THRESHOLD,
            "every_profile_median_ratio_max_exclusive": RATIO_THRESHOLD,
            "conjugation_covariance_relative_residual_max": COVARIANCE_RESIDUAL_MAX,
        },
        "axis": axis,
        "claim_boundary": "Prospective synthetic repeated-exposure validation. Historical revealed seed banks motivated the estimator but are excluded from V11 promotion evidence.",
    }
