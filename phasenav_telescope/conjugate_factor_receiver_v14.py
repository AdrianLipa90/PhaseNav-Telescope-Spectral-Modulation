from __future__ import annotations

import numpy as np

from .conjugate_zeta_v9 import unified_operator_field_conjugate_zeta_v9
from .core import SpectralInputError
from .invariants import KAPPA_INFORMATION
from .modulation import code_cross_correlation, gaussian_phase_windows
from .modulation_factorization_v13 import reconstruct_projected_operator

SCHEMA = "PHASENAV_TELESCOPE_CONJUGATE_FACTOR_RECEIVER_V14"
_EPS = np.finfo(np.float64).eps


def unified_modulation_factorization_conjugate_v14(
    n_sources: int,
    n_frames: int,
    n_bands: int,
    **kwargs,
) -> dict:
    """Apply the existing V13 projection/factorization to the V9 conjugate-symmetric field.

    V14 changes only the upstream field from the legacy V3 finite-product zeta
    surrogate to the already-versioned V9 conjugation-closed surrogate.  The
    Gaussian spectral projection and per-band mean/RMS whitening semantics are
    unchanged from V13.
    """
    field = unified_operator_field_conjugate_zeta_v9(n_sources, n_frames, **kwargs)
    phases = np.mod(np.angle(field), 2.0 * np.pi)
    windows = gaussian_phase_windows(int(n_bands))
    normalized_field = field / KAPPA_INFORMATION
    raw = np.einsum("stk,kb->stb", normalized_field.real, windows, optimize=True)
    spectral_mean = raw.mean(axis=1, keepdims=True)
    centered = raw - spectral_mean
    spectral_rms = np.sqrt(np.mean(centered * centered, axis=1, keepdims=True))
    if np.any(spectral_rms <= 64 * _EPS):
        raise SpectralInputError("degenerate V14 conjugate-factor modulation code")
    codes = centered / spectral_rms
    if not all(np.all(np.isfinite(x)) for x in (codes, spectral_mean, spectral_rms, phases)):
        raise SpectralInputError("non-finite V14 conjugate-factor state")
    return {
        "schema": SCHEMA,
        "codes": codes,
        "spectral_mean": spectral_mean,
        "spectral_rms": spectral_rms,
        "phases": phases,
        "field": field,
        "raw_projected_operator": raw,
        "upstream_operator": "V9_CONJUGATE_SYMMETRIC_ZETA",
        "projection_semantics": "V13_MEAN_RMS_FACTOR_PRESERVING",
        "promotion_status": "CANDIDATE_ONLY",
    }


def v14_structural_receipt(n_sources: int = 2, n_frames: int = 192, n_bands: int = 256) -> dict:
    packet = unified_modulation_factorization_conjugate_v14(n_sources, n_frames, n_bands)
    reconstructed = reconstruct_projected_operator(
        packet["spectral_mean"], packet["spectral_rms"], packet["codes"]
    )
    raw = packet["raw_projected_operator"]
    scale = max(float(np.linalg.norm(raw)), np.finfo(np.float64).tiny)
    corr = code_cross_correlation(packet["codes"])
    offdiag = corr - np.eye(corr.shape[0], dtype=np.float64)
    return {
        "schema": SCHEMA + "_STRUCTURAL_RECEIPT",
        "n_sources": int(n_sources),
        "n_frames": int(n_frames),
        "n_bands": int(n_bands),
        "factor_reconstruction_relative_residual": float(np.linalg.norm(raw - reconstructed) / scale),
        "code_max_abs_cross_correlation": float(np.max(np.abs(offdiag))),
        "upstream_operator": "V9_CONJUGATE_SYMMETRIC_ZETA",
        "projection_semantics": "V13_MEAN_RMS_FACTOR_PRESERVING",
        "promotion_status": "CANDIDATE_ONLY",
    }
