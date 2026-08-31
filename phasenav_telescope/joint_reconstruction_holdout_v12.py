from __future__ import annotations

import numpy as np

from .core import SpectralInputError
from .instrument import (
    calibrated_dynamic_basis,
    estimate_dynamic_amplitudes,
    simulate_instrument,
)
from .joint_reconstruction_v12 import (
    estimate_joint_source_amplitudes,
    joint_source_design,
    polynomial_nuisance_basis,
)
from .modulation import mix_coded_sources
from .robustness_v8a import _profiles
from .synthetic import overlapping_templates
from .unified_modulation import unified_modulation_codes

SCHEMA = "PHASENAV_TELESCOPE_JOINT_RECONSTRUCTION_HOLDOUT_V12"
SIGNAL_SEEDS_V12 = (
    61001, 61007, 61027, 61031, 61043, 61051, 61057, 61091,
    61099, 61121, 61129, 61141, 61151, 61153, 61169, 61211,
    61223, 61231, 61253, 61261, 61283, 61291, 61297, 61331,
)
NULL_SEEDS_V12 = (
    71011, 71023, 71039, 71059, 71069, 71081, 71089, 71119,
    71129, 71143, 71147, 71153, 71161, 71167, 71171, 71191,
    71209, 71233, 71237, 71249, 71257, 71261, 71263, 71287,
)

IDEAL_RMSE_MAX = 1e-11
NOISY_WEAK_GAIN_MIN = 1.10
NOISY_NULL_GAIN_MIN = 1.15
NOISY_STRONG_RATIO_MAX = 1.15
CONDITION_MAX = 1e10


def _trial(seed: int, profile, weak: float, *, n_frames=192, n_bands=256, depth=0.35):
    rng = np.random.default_rng(int(seed))
    templates = overlapping_templates(int(n_bands))
    truth = np.asarray([1.0, float(weak)], dtype=np.float64)
    codes, _, _ = unified_modulation_codes(2, int(n_frames), int(n_bands))
    signal = mix_coded_sources(templates, truth, codes, modulation_depth=float(depth))

    u = np.linspace(-1.0, 1.0, int(n_bands), dtype=np.float64)
    coeff = rng.normal(0.0, [0.42, 0.20, 0.12], size=(int(n_frames), 3))
    continuum = (
        coeff[:, 0, None]
        + coeff[:, 1, None] * u[None, :]
        + coeff[:, 2, None] * (u[None, :] ** 2)
    )
    observation, meta = simulate_instrument(
        signal + continuum,
        seed=int(seed) + 700000,
        profile=profile,
    )
    good = ~np.asarray(meta["bad_pixel_mask"], dtype=bool)

    dynamic = calibrated_dynamic_basis(templates, codes, float(depth), profile)
    legacy = estimate_dynamic_amplitudes(observation, dynamic, good)

    source_design = joint_source_design(templates, codes, float(depth), profile)
    nuisance = polynomial_nuisance_basis(int(n_bands), profile, degree=2)
    joint, receipt = estimate_joint_source_amplitudes(
        observation,
        source_design,
        nuisance,
        good,
        condition_max=CONDITION_MAX,
        return_receipt=True,
    )
    return {
        "seed": int(seed),
        "truth": truth,
        "legacy": np.asarray(legacy, dtype=np.float64),
        "joint": np.asarray(joint, dtype=np.float64),
        "fit_receipt": receipt,
    }


def _summary(rows: list[dict], weak_target: float) -> dict:
    legacy = np.stack([r["legacy"] for r in rows])
    joint = np.stack([r["joint"] for r in rows])
    weak_target = float(weak_target)
    legacy_weak = float(np.sqrt(np.mean((legacy[:, 1] - weak_target) ** 2)))
    joint_weak = float(np.sqrt(np.mean((joint[:, 1] - weak_target) ** 2)))
    legacy_strong = float(np.sqrt(np.mean((legacy[:, 0] - 1.0) ** 2)))
    joint_strong = float(np.sqrt(np.mean((joint[:, 0] - 1.0) ** 2)))
    max_condition = max(float(r["fit_receipt"]["source_normal_condition"]) for r in rows)
    return {
        "n": int(len(rows)),
        "legacy_weak_rmse": legacy_weak,
        "joint_weak_rmse": joint_weak,
        "weak_rmse_gain": float(legacy_weak / max(joint_weak, np.finfo(np.float64).tiny)),
        "legacy_strong_rmse": legacy_strong,
        "joint_strong_rmse": joint_strong,
        "strong_rmse_ratio": float(joint_strong / max(legacy_strong, np.finfo(np.float64).tiny)),
        "max_source_normal_condition": max_condition,
        "all_outputs_finite": bool(np.all(np.isfinite(legacy)) and np.all(np.isfinite(joint))),
    }


def joint_reconstruction_holdout_axis() -> dict:
    if set(SIGNAL_SEEDS_V12) & set(NULL_SEEDS_V12):
        raise SpectralInputError("V12 signal and null seed banks must be disjoint")
    per_profile = {}
    for profile_name, profile in _profiles().items():
        signal_rows = [_trial(seed, profile, 0.06) for seed in SIGNAL_SEEDS_V12]
        null_rows = [_trial(seed, profile, 0.0) for seed in NULL_SEEDS_V12]
        per_profile[profile_name] = {
            "signal": _summary(signal_rows, 0.06),
            "null": _summary(null_rows, 0.0),
        }
    return {
        "axis": "fresh_joint_source_nuisance_reconstruction_v12",
        "signal_seeds": list(SIGNAL_SEEDS_V12),
        "null_seeds": list(NULL_SEEDS_V12),
        "per_profile": per_profile,
    }


def _evaluate_gates(axis: dict) -> dict:
    p = axis["per_profile"]
    ideal_values = [
        p["ideal"]["signal"]["joint_weak_rmse"],
        p["ideal"]["signal"]["joint_strong_rmse"],
        p["ideal"]["null"]["joint_weak_rmse"],
        p["ideal"]["null"]["joint_strong_rmse"],
    ]
    gates = {
        "ideal_absolute_rmse": bool(max(ideal_values) <= IDEAL_RMSE_MAX),
        "all_outputs_finite": True,
        "condition": True,
        "noisy_profiles": {},
    }
    for name in ("baseline", "low_noise", "stress"):
        signal = p[name]["signal"]
        null = p[name]["null"]
        pg = {
            "weak_signal_gain": bool(signal["weak_rmse_gain"] >= NOISY_WEAK_GAIN_MIN),
            "null_crosstalk_gain": bool(null["weak_rmse_gain"] >= NOISY_NULL_GAIN_MIN),
            "strong_signal_nonregression": bool(signal["strong_rmse_ratio"] <= NOISY_STRONG_RATIO_MAX),
        }
        gates["noisy_profiles"][name] = pg
        gates["all_outputs_finite"] = bool(
            gates["all_outputs_finite"]
            and signal["all_outputs_finite"]
            and null["all_outputs_finite"]
        )
        gates["condition"] = bool(
            gates["condition"]
            and signal["max_source_normal_condition"] <= CONDITION_MAX
            and null["max_source_normal_condition"] <= CONDITION_MAX
        )
    passed = bool(
        gates["ideal_absolute_rmse"]
        and gates["all_outputs_finite"]
        and gates["condition"]
        and all(all(x.values()) for x in gates["noisy_profiles"].values())
    )
    gates["pass"] = passed
    return gates


def joint_reconstruction_holdout_packet() -> dict:
    axis = joint_reconstruction_holdout_axis()
    gates = _evaluate_gates(axis)
    return {
        "schema": SCHEMA,
        "status": "V12_FRESH_HOLDOUT_PASS" if gates["pass"] else "V12_FRESH_HOLDOUT_FAIL_CLOSED",
        "promotion_status": "CANDIDATE_NOT_PROMOTED",
        "preregistration": "PHASENAV_TELESCOPE_JOINT_RECONSTRUCTION_PREREG_V12.json",
        "hidden_simulator_metadata_used": False,
        "variance_oracle_used": False,
        "frozen_criteria": {
            "ideal_candidate_absolute_rmse_max": IDEAL_RMSE_MAX,
            "noisy_profile_weak_signal_rmse_gain_min": NOISY_WEAK_GAIN_MIN,
            "noisy_profile_null_crosstalk_rmse_gain_min": NOISY_NULL_GAIN_MIN,
            "noisy_profile_strong_signal_rmse_ratio_max": NOISY_STRONG_RATIO_MAX,
            "normal_matrix_condition_max": CONDITION_MAX,
        },
        "gates": gates,
        "axis": axis,
        "claim_boundary": "Fresh synthetic receiver holdout. PASS is model-level validation only; repository regression and external instrumental validation remain separate gates.",
    }
