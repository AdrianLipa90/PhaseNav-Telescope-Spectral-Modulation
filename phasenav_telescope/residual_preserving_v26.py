from __future__ import annotations
from collections.abc import Mapping
from typing import Any

INPUT_SCHEMA="GREMLIN_RESIDUAL_PRESERVING_SPECTROSCOPY_V0_2"
SCHEMA="PHASENAV_TELESCOPE_RESIDUAL_PRESERVING_ADAPTER_V26"

_ALLOWED={
    "STOCHASTIC_BACKGROUND_COMPATIBLE",
    "SYSTEMATIC_OR_INSTRUMENTAL_CANDIDATE",
    "SYSTEMATIC_DRIFT_CANDIDATE",
    "KNOWN_MODEL_STRUCTURE_CANDIDATE",
    "PERSISTENT_OFFSET_CANDIDATE",
    "UNRESOLVED_STRUCTURED_CANDIDATE",
    "UNRESOLVED_RESIDUAL",
}
_PROFILE_KEYS=(
    "lsf_sigma_px","temporal_memory","wavelength_jitter_sigma_px","gain_drift_fraction",
    "bad_pixel_fraction","read_noise_sigma","shot_noise_scale","correlated_noise",
)

def validate_residual_packet(packet: Mapping[str,Any])->dict[str,Any]:
    if not isinstance(packet,Mapping) or packet.get("schema")!=INPUT_SCHEMA:
        raise ValueError("unsupported residual packet")
    if packet.get("classification") not in _ALLOWED:
        raise ValueError("unsupported residual classification")
    policy=packet.get("policy")
    if not isinstance(policy,Mapping):
        raise ValueError("missing residual policy")
    required={
        "raw_preserved":True,
        "residual_preserved":True,
        "destructive_denoising":False,
        "interpretation_last":True,
        "new_physics_from_residual_only":False,
        "time_fluctuation_claim_allowed":False,
    }
    for key,expected in required.items():
        if policy.get(key) is not expected:
            raise ValueError(f"unsafe residual policy: {key}")
    commitments=packet.get("commitments")
    if not isinstance(commitments,Mapping):
        raise ValueError("missing residual commitments")
    for key in ("raw_sha256","model_sha256","residual_sha256"):
        if not isinstance(commitments.get(key),str) or len(commitments[key])!=64:
            raise ValueError("invalid residual commitment")
    return dict(packet)

def assess_telescope_residual(
    packet: Mapping[str,Any],
    *,
    instrument_profile: Mapping[str,Any],
    observational_controls: Mapping[str,bool],
)->dict[str,Any]:
    p=validate_residual_packet(packet)
    if not isinstance(instrument_profile,Mapping):
        raise ValueError("instrument_profile must be mapping")
    if not isinstance(observational_controls,Mapping):
        raise ValueError("observational_controls must be mapping")
    missing_profile=[k for k in _PROFILE_KEYS if k not in instrument_profile]
    cc=((p.get("metrics") or {}).get("cross_channel_coherence") or {})
    controls={
        "lsf_or_spectral_response":not missing_profile and "lsf_sigma_px" in instrument_profile,
        "wavelength_or_pixel_jitter":observational_controls.get("wavelength_jitter_channel") is True or "wavelength_jitter" in cc,
        "gain_drift":observational_controls.get("gain_channel") is True or "gain" in cc,
        "bad_pixel_mask":observational_controls.get("bad_pixel_mask") is True,
        "detector_noise":not missing_profile and all(k in instrument_profile for k in ("read_noise_sigma","shot_noise_scale","correlated_noise")),
        "timestamp_or_clock":observational_controls.get("timestamps") is True,
        "sampling_alias":observational_controls.get("alias_control") is True,
        "known_spectral_template":observational_controls.get("known_template_control") is True,
    }
    missing=[k for k,v in controls.items() if not v]
    cls=p["classification"]
    if cls in ("SYSTEMATIC_OR_INSTRUMENTAL_CANDIDATE","SYSTEMATIC_DRIFT_CANDIDATE"):
        status="TELESCOPE_SYSTEMATIC_CANDIDATE"
    elif missing:
        status="TELESCOPE_CONTROLS_INCOMPLETE"
    elif cls=="STOCHASTIC_BACKGROUND_COMPATIBLE":
        status="TELESCOPE_STOCHASTIC_COMPATIBLE"
    elif cls=="KNOWN_MODEL_STRUCTURE_CANDIDATE":
        status="TELESCOPE_KNOWN_STRUCTURE_CANDIDATE"
    elif cls in ("UNRESOLVED_STRUCTURED_CANDIDATE","PERSISTENT_OFFSET_CANDIDATE"):
        status="TELESCOPE_STRUCTURED_RESIDUAL_CANDIDATE_NOT_ASTROPHYSICAL"
    else:
        status="TELESCOPE_UNRESOLVED"
    return {
        "schema":SCHEMA,
        "status":status,
        "classification":cls,
        "control_complete":not missing,
        "controls":controls,
        "missing_controls":missing,
        "profile_missing_keys":missing_profile,
        "commitments":dict(p["commitments"]),
        "residual_analysis_sha256":p.get("analysis_sha256"),
        "claims":{
            "astrophysical_modulation_established":False,
            "instrument_independent_signal_established":False,
            "new_physics_established":False,
            "time_fluctuation_established":False,
        },
    }

__all__=["INPUT_SCHEMA","SCHEMA","validate_residual_packet","assess_telescope_residual"]
