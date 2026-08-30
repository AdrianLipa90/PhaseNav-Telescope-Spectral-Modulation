from __future__ import annotations

import numpy as np

from .core import T36, SpectralInputError
from .half_duality_v8a import interleaved_pairs, shifted_nearest_pairs
from .instrument import SpectrographProfile, simulate_instrument
from .multi_exposure_holdout_v8a import (
    CALIBRATION_SEEDS,
    HOLDOUT_SEEDS,
    _predicted_channel_variance,
    calibrated_noise_aware_pair_defect,
)
from .robustness_v8a import WIN_FRACTION_THRESHOLD, RATIO_THRESHOLD, summarize, _profiles
from .unified_modulation import unified_operator_field

SCHEMA = "PHASENAV_TELESCOPE_PAIRWISE_VARIANCE_CALIBRATION_V8B"
_EPS = np.finfo(np.float64).tiny


def pairwise_variance_energy(
    exposures: np.ndarray,
    predicted_variances: np.ndarray,
    bad_masks: np.ndarray | None = None,
) -> dict:
    """Estimate variance scale after exact cancellation of a shared exposure signal.

    For independent repeated exposures y_i = mu + eps_i,

        E[(y_i-y_j)^2] = Var(eps_i) + Var(eps_j).

    The unknown common signal mu therefore cancels before any variance scale is
    estimated.  This removes the self-reference present when each exposure is
    compared with a location estimate built from the same exposure set.
    """
    y = np.asarray(exposures, dtype=np.float64)
    pv = np.asarray(predicted_variances, dtype=np.float64)
    if y.ndim != 3 or y.shape[2] != T36 or not np.all(np.isfinite(y)):
        raise SpectralInputError("exposures must be finite with shape (exposures,frames,36)")
    if pv.shape != y.shape or not np.all(np.isfinite(pv)) or np.any(pv < 0.0):
        raise SpectralInputError("predicted_variances must match exposures and be finite/nonnegative")
    if y.shape[0] < 2:
        raise SpectralInputError("pairwise calibration requires at least two exposures")

    if bad_masks is None:
        bad = np.zeros((y.shape[0], T36), dtype=bool)
    else:
        bad = np.asarray(bad_masks, dtype=bool)
        if bad.shape != (y.shape[0], T36):
            raise SpectralInputError("bad_masks must have shape (exposures,36)")

    empirical = 0.0
    predicted = 0.0
    n_values = 0
    n_pairs = 0
    for i in range(y.shape[0]):
        for j in range(i + 1, y.shape[0]):
            good = ~(bad[i] | bad[j])
            if not np.any(good):
                continue
            d = y[i, :, good] - y[j, :, good]
            empirical += float(np.sum(d * d))
            predicted += float(np.sum(pv[i, :, good] + pv[j, :, good]))
            n_values += int(d.size)
            n_pairs += 1

    if n_pairs == 0:
        raise SpectralInputError("no valid exposure pairs remain after masking")
    return {
        "empirical_difference_energy": float(empirical),
        "predicted_difference_variance": float(predicted),
        "n_values": int(n_values),
        "n_exposure_pairs": int(n_pairs),
    }


def estimate_pairwise_variance_scale(
    exposures: np.ndarray,
    predicted_variances: np.ndarray,
    bad_masks: np.ndarray | None = None,
) -> dict:
    totals = pairwise_variance_energy(exposures, predicted_variances, bad_masks)
    empirical = float(totals["empirical_difference_energy"])
    predicted = float(totals["predicted_difference_variance"])
    if predicted <= _EPS:
        if empirical <= 1e-24:
            alpha = 1.0
        else:
            raise SpectralInputError("nonzero pairwise residual with zero predicted variance")
    else:
        alpha = empirical / predicted
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise SpectralInputError("invalid pairwise variance scale")
    return {"alpha": float(alpha), **totals}


def calibrate_profile_variance_scale_pairwise(
    field: np.ndarray,
    profile: SpectrographProfile,
    *,
    seeds=CALIBRATION_SEEDS,
) -> dict:
    f = np.asarray(field, dtype=np.complex128)
    if f.ndim != 3 or f.shape[2] != T36:
        raise SpectralInputError("field must have shape (sources,frames,36)")
    seed_tuple = tuple(int(x) for x in seeds)
    if len(seed_tuple) < 2 or len(set(seed_tuple)) != len(seed_tuple):
        raise SpectralInputError("pairwise calibration requires at least two distinct seeds")

    empirical = 0.0
    predicted = 0.0
    n_values = 0
    n_pairs = 0
    for source_index in range(f.shape[0]):
        ys = []
        pvs = []
        masks = []
        for seed in seed_tuple:
            observed, meta = simulate_instrument(
                np.abs(f[source_index]),
                seed=seed + 1000 * source_index,
                profile=profile,
            )
            ys.append(observed)
            pvs.append(_predicted_channel_variance(observed, profile))
            masks.append(np.asarray(meta["bad_pixel_mask"], dtype=bool))
        totals = pairwise_variance_energy(np.stack(ys), np.stack(pvs), np.stack(masks))
        empirical += float(totals["empirical_difference_energy"])
        predicted += float(totals["predicted_difference_variance"])
        n_values += int(totals["n_values"])
        n_pairs += int(totals["n_exposure_pairs"])

    if predicted <= _EPS:
        if empirical <= 1e-24:
            alpha = 1.0
        else:
            raise SpectralInputError("nonzero pairwise calibration residual with zero predicted variance")
    else:
        alpha = empirical / predicted
    if not np.isfinite(alpha) or alpha <= 0.0:
        raise SpectralInputError("invalid calibrated pairwise variance scale")
    return {
        "alpha": float(alpha),
        "empirical_difference_energy": float(empirical),
        "predicted_difference_variance": float(predicted),
        "n_values": int(n_values),
        "n_exposure_pairs": int(n_pairs),
        "seeds": list(seed_tuple),
        "signal_nuisance_cancellation": "EXACT_BY_EXPOSURE_DIFFERENCE",
    }


def pairwise_calibrated_holdout_axis(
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
        cal = calibrate_profile_variance_scale_pairwise(field, profile, seeds=calibration_seeds)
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
        "axis": "pairwise_variance_calibrated_holdout",
        "calibration_seeds": [int(x) for x in calibration_seeds],
        "holdout_seeds": [int(x) for x in holdout_seeds],
        "calibrations": calibrations,
        "rows": rows,
        "per_profile": per_profile,
        "summary": summarize(rows),
    }


def pairwise_calibration_packet() -> dict:
    axis = pairwise_calibrated_holdout_axis()
    passed = bool(axis["summary"]["pass"] and axis["summary"]["win_fraction"] >= WIN_FRACTION_THRESHOLD)
    return {
        "schema": SCHEMA,
        "status": "PAIRWISE_CALIBRATED_HOLDOUT_PASS" if passed else "PAIRWISE_CALIBRATED_HOLDOUT_FAIL_CLOSED",
        "promotion_status": "CANDIDATE_NOT_PROMOTED",
        "shift_reveal_gate": "OPEN" if passed else "NOT_OPEN",
        "v7_shift_labels_used": False,
        "frozen_criteria": {
            "win_fraction_min": WIN_FRACTION_THRESHOLD,
            "median_ratio_max_exclusive": RATIO_THRESHOLD,
        },
        "method": {
            "calibration": "PAIRWISE_EXPOSURE_DIFFERENCE",
            "shared_signal_cancellation": "y_i-y_j",
            "variance_identity": "Var(y_i-y_j)=Var(e_i)+Var(e_j)",
            "holdout_statistic": "UNCHANGED_FROM_V8A",
        },
        "axis": axis,
        "claim_boundary": "V8B changes only the nuisance-signal treatment in detector variance calibration. V8A thresholds and holdout seeds remain frozen. A failed V8B packet remains candidate-only and keeps the shift-reveal gate closed.",
    }
