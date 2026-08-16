from __future__ import annotations

import numpy as np

from .core import T36, SpectralInputError
from .half_duality_v8a import interleaved_pairs, shifted_nearest_pairs, validate_pairing
from .instrument import SpectrographProfile, simulate_instrument
from .noise_aware_pair_v8a import detector_noise_mixing_matrix, detector_noise_sigma
from .robustness_v8a import WIN_FRACTION_THRESHOLD, RATIO_THRESHOLD, summarize, _profiles
from .unified_modulation import unified_operator_field

SCHEMA = "PHASENAV_TELESCOPE_MULTI_EXPOSURE_HOLDOUT_V8A"
CALIBRATION_SEEDS = (401, 503, 607, 709, 811)
HOLDOUT_SEEDS = (907, 1009, 1103, 1201, 1301)
_EPS = np.finfo(np.float64).tiny


def _predicted_channel_variance(observation: np.ndarray, profile: SpectrographProfile) -> np.ndarray:
    y = np.asarray(observation, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != T36 or not np.all(np.isfinite(y)):
        raise SpectralInputError("observation must be finite with shape (frames,36)")
    sigma = detector_noise_sigma(y, profile)
    W = detector_noise_mixing_matrix(profile)
    return np.einsum("ji,ti->tj", W * W, sigma * sigma, optimize=True)


def calibrate_profile_variance_scale(field: np.ndarray, profile: SpectrographProfile, *, seeds=CALIBRATION_SEEDS) -> dict:
    f = np.asarray(field, dtype=np.complex128)
    if f.ndim != 3 or f.shape[2] != T36:
        raise SpectralInputError("field must have shape (sources,frames,36)")
    exposures = []
    metas = []
    for seed in seeds:
        for source_index in range(f.shape[0]):
            observed, meta = simulate_instrument(
                np.abs(f[source_index]),
                seed=int(seed) + 1000 * source_index,
                profile=profile,
            )
            exposures.append((source_index, observed))
            metas.append(meta)
    by_source: dict[int, list[np.ndarray]] = {}
    for source_index, observed in exposures:
        by_source.setdefault(source_index, []).append(observed)
    references = {s: np.median(np.stack(vals, axis=0), axis=0) for s, vals in by_source.items()}
    empirical = 0.0
    predicted = 0.0
    n_values = 0
    for (source_index, observed), meta in zip(exposures, metas):
        residual = observed - references[source_index]
        pred = _predicted_channel_variance(observed, profile)
        good = ~np.asarray(meta["bad_pixel_mask"], dtype=bool)
        if good.shape != (T36,):
            raise SpectralInputError("bad pixel mask must have shape (36,)")
        empirical += float(np.sum(residual[:, good] ** 2))
        predicted += float(np.sum(pred[:, good]))
        n_values += int(residual[:, good].size)
    if predicted <= _EPS:
        if empirical <= 1e-24:
            alpha = 1.0
        else:
            raise SpectralInputError("nonzero calibration residual with zero predicted detector variance")
    else:
        alpha = empirical / predicted
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise SpectralInputError("invalid calibrated variance scale")
    return {
        "alpha": float(alpha),
        "empirical_residual_energy": float(empirical),
        "predicted_noise_energy": float(predicted),
        "n_values": int(n_values),
        "seeds": [int(x) for x in seeds],
    }


def calibrated_noise_aware_pair_defect(
    observation: np.ndarray,
    profile: SpectrographProfile,
    variance_scale: float,
    pairs=None,
    *,
    bad_pixel_mask: np.ndarray | None = None,
) -> float:
    y = np.asarray(observation, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != T36 or not np.all(np.isfinite(y)):
        raise SpectralInputError("observation must be finite with shape (frames,36)")
    alpha = float(variance_scale)
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise SpectralInputError("variance_scale must be positive and finite")
    p = validate_pairing(interleaved_pairs() if pairs is None else pairs)
    bad = np.zeros(T36, dtype=bool) if bad_pixel_mask is None else np.asarray(bad_pixel_mask, dtype=bool)
    if bad.shape != (T36,):
        raise SpectralInputError("bad_pixel_mask must have shape (36,)")
    amp = np.maximum(np.abs(y), _EPS)
    sigma = detector_noise_sigma(y, profile)
    W = detector_noise_mixing_matrix(profile)
    scores = []
    for a, b in p:
        if bad[a] or bad[b]:
            continue
        h = np.log(amp[:, a] / amp[:, b])
        wa, wb = W[a], W[b]
        var_a = np.sum((wa[None, :] ** 2) * (sigma ** 2), axis=1)
        var_b = np.sum((wb[None, :] ** 2) * (sigma ** 2), axis=1)
        cov_ab = np.sum((wa * wb)[None, :] * (sigma ** 2), axis=1)
        var_h = alpha * np.maximum(
            var_a / (amp[:, a] ** 2)
            + var_b / (amp[:, b] ** 2)
            - 2.0 * cov_ab / (amp[:, a] * amp[:, b]),
            0.0,
        )
        debiased_energy = np.maximum(h * h - var_h, 0.0)
        reliability = 1.0 / (1.0 + var_h)
        denom = float(np.sum(reliability))
        if denom > 0.0:
            scores.append(float(np.sum(reliability * debiased_energy) / denom))
    if not scores:
        raise SpectralInputError("no valid complementary pairs remain after masking")
    return float(np.mean(scores))


def multi_exposure_holdout_axis(
    n_sources: int = 8,
    n_frames: int = 128,
    *,
    calibration_seeds=CALIBRATION_SEEDS,
    holdout_seeds=HOLDOUT_SEEDS,
) -> dict:
    if set(map(int, calibration_seeds)) & set(map(int, holdout_seeds)):
        raise SpectralInputError("calibration and holdout seeds must be disjoint")
    field = unified_operator_field(n_sources, n_frames)
    rows = []
    per_profile = {}
    calibrations = {}
    for profile_name, profile in _profiles().items():
        cal = calibrate_profile_variance_scale(field, profile, seeds=calibration_seeds)
        calibrations[profile_name] = cal
        profile_rows = []
        for source_index in range(n_sources):
            cint_values = []
            cshift_values = []
            for seed in holdout_seeds:
                observed, meta = simulate_instrument(
                    np.abs(field[source_index]),
                    seed=int(seed) + 1000 * source_index,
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
                raise SpectralInputError("holdout shifted-nearest defect must be positive")
            ratio = float(cint / cshift)
            row = {
                "profile": profile_name,
                "source_index": int(source_index),
                "n_exposures": int(len(tuple(holdout_seeds))),
                "interleaved": cint,
                "shifted_nearest": cshift,
                "ratio": ratio,
                "win": bool(ratio < RATIO_THRESHOLD),
            }
            rows.append(row)
            profile_rows.append(row)
        per_profile[profile_name] = summarize(profile_rows)
    return {
        "axis": "prospective_multi_exposure_holdout",
        "calibration_seeds": [int(x) for x in calibration_seeds],
        "holdout_seeds": [int(x) for x in holdout_seeds],
        "calibrations": calibrations,
        "rows": rows,
        "per_profile": per_profile,
        "summary": summarize(rows),
    }


def multi_exposure_holdout_packet() -> dict:
    axis = multi_exposure_holdout_axis()
    passed = bool(axis["summary"]["pass"] and axis["summary"]["win_fraction"] >= WIN_FRACTION_THRESHOLD)
    return {
        "schema": SCHEMA,
        "status": "MULTI_EXPOSURE_HOLDOUT_PASS" if passed else "MULTI_EXPOSURE_HOLDOUT_FAIL_CLOSED",
        "promotion_status": "CANDIDATE_NOT_PROMOTED",
        "shift_reveal_gate": "OPEN" if passed else "NOT_OPEN",
        "v7_shift_labels_used": False,
        "frozen_criteria": {
            "win_fraction_min": WIN_FRACTION_THRESHOLD,
            "median_ratio_max_exclusive": RATIO_THRESHOLD,
        },
        "preregistration": "PHASENAV_TELESCOPE_MULTI_EXPOSURE_PREREG_V8A.json",
        "axis": axis,
        "claim_boundary": "Prospective holdout inside the same synthetic instrument model. Calibration and holdout exposures are disjoint. PASS would open the preregistered shift-reveal gate but would not constitute laboratory or telescope validation.",
    }
