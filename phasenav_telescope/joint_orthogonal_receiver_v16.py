from __future__ import annotations

from .instrument import SpectrographProfile
from .joint_reconstruction_v12 import (
    estimate_joint_source_amplitudes,
    joint_source_design,
    polynomial_nuisance_basis,
)
from .source_orthogonal_codes_v15 import unified_modulation_source_orthogonal_v15

SCHEMA = "PHASENAV_TELESCOPE_JOINT_ORTHOGONAL_RECEIVER_V16"


def joint_orthogonal_receiver_components(
    templates,
    *,
    n_frames: int,
    n_bands: int,
    modulation_depth: float = 0.35,
    profile: SpectrographProfile | None = None,
):
    """Compose V15 source-orthogonal codes with the unchanged V12 joint receiver."""
    pr = profile or SpectrographProfile()
    packet = unified_modulation_source_orthogonal_v15(
        int(templates.shape[0]), int(n_frames), int(n_bands)
    )
    design = joint_source_design(templates, packet["codes"], float(modulation_depth), pr)
    nuisance = polynomial_nuisance_basis(int(n_bands), pr, degree=2)
    return {
        "schema": SCHEMA,
        "codes": packet["codes"],
        "source_design": design,
        "nuisance_basis": nuisance,
        "profile": pr,
        "promotion_status": "CANDIDATE_ONLY",
    }


def estimate_joint_orthogonal_amplitudes(
    observation,
    templates,
    *,
    good_mask=None,
    modulation_depth: float = 0.35,
    profile: SpectrographProfile | None = None,
    return_receipt: bool = False,
):
    pr = profile or SpectrographProfile()
    comp = joint_orthogonal_receiver_components(
        templates,
        n_frames=int(observation.shape[0]),
        n_bands=int(observation.shape[1]),
        modulation_depth=float(modulation_depth),
        profile=pr,
    )
    return estimate_joint_source_amplitudes(
        observation,
        comp["source_design"],
        comp["nuisance_basis"],
        good_mask,
        return_receipt=return_receipt,
    )
