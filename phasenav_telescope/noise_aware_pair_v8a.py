from __future__ import annotations

import numpy as np

from .core import T36, SpectralInputError
from .half_duality_v8a import interleaved_pairs, shifted_nearest_pairs, validate_pairing
from .instrument import SpectrographProfile, simulate_instrument
from .robustness_v8a import FROZEN_SEEDS, WIN_FRACTION_THRESHOLD, RATIO_THRESHOLD, summarize, _profiles
from .unified_modulation import unified_operator_field

SCHEMA = "PHASENAV_TELESCOPE_NOISE_AWARE_PAIR_V8A"
_EPS = np.finfo(np.float64).tiny


def detector_noise_mixing_matrix(profile: SpectrographProfile, n_channels: int = T36) -> np.ndarray:
    profile.validate()
    c = float(profile.correlated_noise)
    center = 1.0 - 0.7 * c
    left = 0.5 * c
    right = 0.2 * c
    W = np.zeros((n_channels, n_channels), dtype=np.float64)
    for j in range(n_channels):
        W[j, j] = center
        W[j, (j - 1) % n_channels] = left
        W[j, (j + 1) % n_channels] = right
    return W


def detector_noise_sigma(observation: np.ndarray, profile: SpectrographProfile) -> np.ndarray:
    y = np.asarray(observation, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != T36 or not np.all(np.isfinite(y)):
        raise SpectralInputError("observation must be finite with shape (frames,36)")
    profile.validate()
    amp = np.abs(y)
    return float(profile.read_noise_sigma) + float(profile.shot_noise_scale) * np.sqrt(np.maximum(amp, 0.0) + 0.05)


def noise_aware_pair_defect(
    observation: np.ndarray,
    profile: SpectrographProfile,
    pairs=None,
    *,
    bad_pixel_mask: np.ndarray | None = None,
) -> float:
    y = np.asarray(observation, dtype=np.float64)
    if y.ndim != 2 or y.shape[1] != T36 or not np.all(np.isfinite(y)):
        raise SpectralInputError("observation must be finite with shape (frames,36)")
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
        var_h = np.maximum(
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


def noise_aware_pair_ratio(
    observation: np.ndarray,
    profile: SpectrographProfile,
    *,
    bad_pixel_mask: np.ndarray | None = None,
) -> dict:
    cint = noise_aware_pair_defect(observation, profile, interleaved_pairs(), bad_pixel_mask=bad_pixel_mask)
    cshift = noise_aware_pair_defect(observation, profile, shifted_nearest_pairs(), bad_pixel_mask=bad_pixel_mask)
    if cshift <= 0.0:
        raise SpectralInputError("noise-aware shifted-nearest defect must be positive")
    ratio = float(cint / cshift)
    return {
        "interleaved": float(cint),
        "shifted_nearest": float(cshift),
        "ratio": ratio,
        "win": bool(ratio < RATIO_THRESHOLD),
    }


def noise_aware_stochastic_axis(n_sources: int = 8, n_frames: int = 128, seeds=FROZEN_SEEDS) -> dict:
    field = unified_operator_field(n_sources, n_frames)
    rows = []
    per_profile = {}
    for profile_name, profile in _profiles().items():
        profile_rows = []
        for seed in seeds:
            for source_index in range(n_sources):
                observed, meta = simulate_instrument(
                    np.abs(field[source_index]),
                    seed=int(seed) + 1000 * source_index,
                    profile=profile,
                )
                r = noise_aware_pair_ratio(observed, profile, bad_pixel_mask=meta["bad_pixel_mask"])
                r.update({"profile": profile_name, "seed": int(seed), "source_index": source_index})
                rows.append(r)
                profile_rows.append(r)
        per_profile[profile_name] = summarize(profile_rows)
    return {"axis": "noise_aware_stochastic", "rows": rows, "per_profile": per_profile, "summary": summarize(rows)}


def noise_aware_packet() -> dict:
    axis = noise_aware_stochastic_axis()
    passed = bool(axis["summary"]["pass"])
    return {
        "schema": SCHEMA,
        "status": "NOISE_AWARE_GATE_PASS" if passed else "NOISE_AWARE_PARTIAL_RECOVERY_FAIL_CLOSED",
        "promotion_status": "CANDIDATE_NOT_PROMOTED",
        "shift_reveal_gate": "OPEN" if passed else "NOT_OPEN",
        "v7_shift_labels_used": False,
        "frozen_criteria": {
            "win_fraction_min": WIN_FRACTION_THRESHOLD,
            "median_ratio_max_exclusive": RATIO_THRESHOLD,
        },
        "method": {
            "pairing": "FROZEN_INTERLEAVED_V8A",
            "noise_model": "CURRENT_SYNTHETIC_SPECTROGRAPH_PROFILE",
            "variance_propagation": "DELTA_METHOD_FOR_LOG_GAIN_RATIO",
            "debiased_energy": "max(h^2-Var(h),0)",
            "reliability_weight": "1/(1+Var(h))",
            "bad_pixel_policy": "exclude pairs touching declared bad channels",
        },
        "axis": axis,
        "claim_boundary": "The statistic is derived from the current synthetic detector noise model and is not fitted to V7 shifts. Failure does not falsify the deterministic pair geometry; it keeps the shift-reveal gate closed.",
    }
