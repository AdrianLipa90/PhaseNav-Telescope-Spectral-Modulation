from __future__ import annotations

import numpy as np

from .instrument import SpectrographProfile
from .joint_reconstruction_v12 import (
    estimate_joint_source_amplitudes,
    joint_source_design,
    polynomial_nuisance_basis,
)
from .observational_contract_v18 import ObservationalSpectralContract
from .synthetic import overlapping_templates
from .unified_modulation import unified_modulation_codes
from phasenav_telescope_v5.data.receiver_adapter import receiver_ready_observation

SCHEMA = "PHASENAV_TELESCOPE_REAL_BACKGROUND_INJECTION_V20"


def observational_identity_profile() -> SpectrographProfile:
    """Identity forward profile for already calibrated/extracted observations."""
    return SpectrographProfile(
        lsf_sigma_px=0.0,
        temporal_memory=0.0,
        wavelength_jitter_sigma_px=0.0,
        gain_drift_fraction=0.0,
        bad_pixel_fraction=0.0,
        read_noise_sigma=0.0,
        shot_noise_scale=0.0,
        correlated_noise=0.0,
    )


def _templates(n_sources: int, n_bands: int, templates=None) -> np.ndarray:
    if templates is None:
        if int(n_sources) != 2:
            raise ValueError("default V20 templates are defined for exactly two injected sources")
        t = overlapping_templates(int(n_bands))
    else:
        t = np.asarray(templates, dtype=np.float64)
    if t.shape != (int(n_sources), int(n_bands)) or not np.all(np.isfinite(t)):
        raise ValueError("templates must be finite with shape [sources,bands]")
    return t


def injection_recovery_trial(
    contract: ObservationalSpectralContract,
    amplitudes,
    *,
    templates=None,
    modulation_depth: float = 0.35,
    nuisance_degree: int = 2,
    null_shift: int | None = None,
) -> dict:
    """Inject known coded sources into an observational background and recover differentially.

    The acquired observation is always kept as a control.  The reported source
    estimate is ``a_hat(background + injection) - a_hat(background)`` so fixed
    leakage from the real target/background is removed by the same linear
    receiver.  The injected PhaseNav signal is synthetic by construction; only
    the background/noise/systematics originate from the observational contract.
    """
    background, good = receiver_ready_observation(contract)
    n_frames, n_bands = background.shape
    if n_frames < 16 or n_bands < 144:
        raise ValueError("V20 requires at least 16 integrations and 144 spectral bands")

    a = np.asarray(amplitudes, dtype=np.float64).reshape(-1)
    if a.size < 1 or not np.all(np.isfinite(a)):
        raise ValueError("amplitudes must be a finite non-empty vector")
    if not (0.0 < float(modulation_depth) < 1.0):
        raise ValueError("modulation_depth must be in (0,1)")
    if int(nuisance_degree) < 0 or int(nuisance_degree) > 5:
        raise ValueError("nuisance_degree must be in [0,5]")

    t = _templates(a.size, n_bands, templates)
    codes, phases, field = unified_modulation_codes(a.size, n_frames, n_bands)
    profile = observational_identity_profile()
    design = joint_source_design(t, codes, float(modulation_depth), profile)
    nuisance = polynomial_nuisance_basis(n_bands, profile, degree=int(nuisance_degree))
    injected_signal = np.einsum("s,stb->tb", a, design, optimize=True)
    injected_observation = background + injected_signal

    control_hat, control_receipt = estimate_joint_source_amplitudes(
        background,
        design,
        nuisance,
        good,
        return_receipt=True,
    )
    injected_hat, injected_receipt = estimate_joint_source_amplitudes(
        injected_observation,
        design,
        nuisance,
        good,
        return_receipt=True,
    )
    differential = injected_hat - control_hat
    error = differential - a

    result = {
        "schema": SCHEMA,
        "status": "INJECTION_RECOVERY_EXECUTED",
        "background_origin": "OBSERVATIONAL_CONTRACT",
        "injected_signal_origin": "SYNTHETIC_PHASE_NAV_CODE",
        "n_frames": int(n_frames),
        "n_bands": int(n_bands),
        "n_sources": int(a.size),
        "modulation_depth": float(modulation_depth),
        "nuisance_degree": int(nuisance_degree),
        "injected_amplitudes": [float(x) for x in a],
        "control_estimate": [float(x) for x in control_hat],
        "injected_estimate": [float(x) for x in injected_hat],
        "differential_estimate": [float(x) for x in differential],
        "recovery_error": [float(x) for x in error],
        "recovery_rmse": float(np.sqrt(np.mean(error * error))),
        "max_abs_recovery_error": float(np.max(np.abs(error))),
        "universally_good_channels": int(np.sum(good)),
        "control_source_condition": float(control_receipt["source_normal_condition"]),
        "control_nuisance_condition": float(control_receipt["nuisance_normal_condition"]),
        "injected_source_condition": float(injected_receipt["source_normal_condition"]),
        "injected_nuisance_condition": float(injected_receipt["nuisance_normal_condition"]),
        "variance_oracle_used": bool(
            control_receipt["variance_oracle_used"] or injected_receipt["variance_oracle_used"]
        ),
        "hidden_simulator_metadata_used": bool(
            control_receipt["hidden_simulator_metadata_used"]
            or injected_receipt["hidden_simulator_metadata_used"]
        ),
        "contract_instrument": contract.instrument,
        "contract_axis_mode": contract.axis_mode,
        "contract_noise_model_status": contract.noise_model_status,
        "contract_provenance": contract.provenance,
        "phase_shape": [int(x) for x in phases.shape],
        "field_shape": [int(x) for x in field.shape],
    }

    if null_shift is not None:
        shift = int(null_shift) % n_frames
        if shift == 0:
            raise ValueError("null_shift must be non-zero modulo the frame count")
        null_codes = np.roll(codes, shift, axis=1)
        null_design = joint_source_design(t, null_codes, float(modulation_depth), profile)
        null_control = estimate_joint_source_amplitudes(background, null_design, nuisance, good)
        null_injected = estimate_joint_source_amplitudes(injected_observation, null_design, nuisance, good)
        null_differential = null_injected - null_control
        result["null_control"] = {
            "shift_frames": int(shift),
            "differential_estimate": [float(x) for x in null_differential],
            "norm": float(np.linalg.norm(null_differential)),
            "true_code_norm": float(np.linalg.norm(differential)),
        }

    return result


__all__ = ["SCHEMA", "observational_identity_profile", "injection_recovery_trial"]
