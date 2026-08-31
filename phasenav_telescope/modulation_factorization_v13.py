from __future__ import annotations

import numpy as np

from .core import SpectralInputError
from .invariants import KAPPA_INFORMATION
from .modulation import gaussian_phase_windows
from .unified_modulation import unified_operator_field

SCHEMA = "PHASENAV_TELESCOPE_FACTOR_PRESERVING_CODES_V13"
_EPS = np.finfo(np.float64).eps


def reconstruct_projected_operator(
    spectral_mean: np.ndarray,
    spectral_rms: np.ndarray,
    whitened_codes: np.ndarray,
) -> np.ndarray:
    mean = np.asarray(spectral_mean, dtype=np.float64)
    rms = np.asarray(spectral_rms, dtype=np.float64)
    codes = np.asarray(whitened_codes, dtype=np.float64)
    if codes.ndim != 3 or mean.shape != (codes.shape[0], 1, codes.shape[2]):
        raise SpectralInputError("spectral_mean must have shape (sources,1,bands)")
    if rms.shape != mean.shape:
        raise SpectralInputError("spectral_rms must match spectral_mean")
    if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(rms)) or not np.all(np.isfinite(codes)):
        raise SpectralInputError("non-finite V13 factor input")
    if np.any(rms <= 64 * _EPS):
        raise SpectralInputError("spectral_rms must be strictly positive")
    return mean + rms * codes


def unified_modulation_factorization_v13(
    n_sources: int,
    n_frames: int,
    n_bands: int,
    **kwargs,
) -> dict:
    """Expose the mean/RMS factors already used by the current whitening path.

    The transmitted code is exactly the existing per-band-whitened V3 code.
    V13 only preserves the discarded mean and RMS factors so that the real
    projected operator can be reconstructed exactly as mean + rms * code.
    """
    field = unified_operator_field(n_sources, n_frames, **kwargs)
    phases = np.mod(np.angle(field), 2.0 * np.pi)
    windows = gaussian_phase_windows(int(n_bands))
    normalized_field = field / KAPPA_INFORMATION
    raw = np.einsum("stk,kb->stb", normalized_field.real, windows, optimize=True)
    spectral_mean = raw.mean(axis=1, keepdims=True)
    centered = raw - spectral_mean
    spectral_rms = np.sqrt(np.mean(centered * centered, axis=1, keepdims=True))
    if np.any(spectral_rms <= 64 * _EPS):
        raise SpectralInputError("degenerate factor-preserving modulation code")
    codes = centered / spectral_rms
    if not (
        np.all(np.isfinite(codes))
        and np.all(np.isfinite(spectral_mean))
        and np.all(np.isfinite(spectral_rms))
    ):
        raise SpectralInputError("non-finite V13 modulation factorization")
    return {
        "schema": SCHEMA,
        "codes": codes,
        "spectral_mean": spectral_mean,
        "spectral_rms": spectral_rms,
        "phases": phases,
        "field": field,
        "raw_projected_operator": raw,
        "legacy_code_changed": False,
        "promotion_status": "CANDIDATE_ONLY",
    }


def factorization_receipt(n_sources: int = 2, n_frames: int = 192, n_bands: int = 256) -> dict:
    packet = unified_modulation_factorization_v13(n_sources, n_frames, n_bands)
    reconstructed = reconstruct_projected_operator(
        packet["spectral_mean"], packet["spectral_rms"], packet["codes"]
    )
    raw = packet["raw_projected_operator"]
    scale = max(float(np.linalg.norm(raw)), np.finfo(np.float64).tiny)
    code_rms = np.sqrt(np.mean(packet["codes"] * packet["codes"], axis=1))
    return {
        "schema": SCHEMA + "_RECEIPT",
        "vector_dimension": int(packet["field"].shape[2]),
        "n_sources": int(n_sources),
        "n_frames": int(n_frames),
        "n_bands": int(n_bands),
        "reconstruction_relative_residual": float(np.linalg.norm(raw - reconstructed) / scale),
        "spectral_rms_min": float(np.min(packet["spectral_rms"])),
        "spectral_rms_max": float(np.max(packet["spectral_rms"])),
        "spectral_rms_dynamic_range": float(
            np.max(packet["spectral_rms"]) / np.min(packet["spectral_rms"])
        ),
        "whitened_code_rms_min": float(np.min(code_rms)),
        "whitened_code_rms_max": float(np.max(code_rms)),
        "legacy_code_changed": False,
        "promotion_status": "CANDIDATE_ONLY",
        "claim_boundary": "V13 exposes factors already computed by the existing whitening path and preserves the transmitted code exactly.",
    }
