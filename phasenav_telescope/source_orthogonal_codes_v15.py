from __future__ import annotations

import numpy as np

from .conjugate_factor_receiver_v14 import unified_modulation_factorization_conjugate_v14
from .core import SpectralInputError
from .modulation import code_cross_correlation

SCHEMA = "PHASENAV_TELESCOPE_SOURCE_ORTHOGONAL_CODES_V15"
_EPS = np.finfo(np.float64).eps


def source_code_gram(codes: np.ndarray) -> np.ndarray:
    c = np.asarray(codes, dtype=np.float64)
    if c.ndim != 3 or not np.all(np.isfinite(c)):
        raise SpectralInputError("codes must be finite with shape (sources,frames,bands)")
    return np.einsum("stb,rtb->sr", c, c, optimize=True) / (c.shape[1] * c.shape[2])


def symmetric_source_whitener(codes: np.ndarray) -> np.ndarray:
    """Return the symmetric inverse square root of the source-code Gram matrix."""
    gram = source_code_gram(codes)
    eigvals, eigvecs = np.linalg.eigh(gram)
    floor = 64.0 * _EPS * max(float(np.max(eigvals)), 1.0)
    if np.any(~np.isfinite(eigvals)) or float(np.min(eigvals)) <= floor:
        raise SpectralInputError("source-code Gram matrix is singular or ill-conditioned")
    inv_sqrt = (eigvecs * (1.0 / np.sqrt(eigvals))[None, :]) @ eigvecs.T
    if not np.all(np.isfinite(inv_sqrt)):
        raise SpectralInputError("non-finite source whitener")
    return inv_sqrt


def orthogonalize_source_codes(codes: np.ndarray) -> dict:
    """Whiten source carriers globally, then restore exact per-band unit temporal RMS.

    The whitening is computed only from deterministic generated codes.  No
    observation, target amplitude, noise realization, or validation label enters
    the transform.
    """
    c = np.asarray(codes, dtype=np.float64)
    whitener = symmetric_source_whitener(c)
    whitened = np.einsum("sr,rtb->stb", whitener, c, optimize=True)
    per_band_rms = np.sqrt(np.mean(whitened * whitened, axis=1, keepdims=True))
    if np.any(per_band_rms <= 64 * _EPS):
        raise SpectralInputError("degenerate V15 source-whitened code")
    normalized = whitened / per_band_rms
    if not np.all(np.isfinite(normalized)):
        raise SpectralInputError("non-finite V15 source-orthogonal code")
    return {
        "codes": normalized,
        "source_whitener": whitener,
        "pre_normalization_gram": source_code_gram(c),
        "post_normalization_gram": source_code_gram(normalized),
        "per_band_rms": np.sqrt(np.mean(normalized * normalized, axis=1)),
    }


def unified_modulation_source_orthogonal_v15(
    n_sources: int,
    n_frames: int,
    n_bands: int,
    **kwargs,
) -> dict:
    upstream = unified_modulation_factorization_conjugate_v14(
        n_sources, n_frames, n_bands, **kwargs
    )
    orth = orthogonalize_source_codes(upstream["codes"])
    return {
        "schema": SCHEMA,
        "codes": orth["codes"],
        "source_whitener": orth["source_whitener"],
        "pre_normalization_gram": orth["pre_normalization_gram"],
        "post_normalization_gram": orth["post_normalization_gram"],
        "per_band_rms": orth["per_band_rms"],
        "phases": upstream["phases"],
        "field": upstream["field"],
        "spectral_mean": upstream["spectral_mean"],
        "spectral_rms": upstream["spectral_rms"],
        "upstream_operator": "V14_CONJUGATE_FACTOR_RECEIVER",
        "observation_data_used_for_whitening": False,
        "promotion_status": "CANDIDATE_ONLY",
    }


def v15_structural_receipt(n_sources: int = 2, n_frames: int = 192, n_bands: int = 256) -> dict:
    packet = unified_modulation_source_orthogonal_v15(n_sources, n_frames, n_bands)
    corr = code_cross_correlation(packet["codes"])
    offdiag = corr - np.eye(corr.shape[0], dtype=np.float64)
    rms_error = float(np.max(np.abs(packet["per_band_rms"] - 1.0)))
    return {
        "schema": SCHEMA + "_STRUCTURAL_RECEIPT",
        "n_sources": int(n_sources),
        "n_frames": int(n_frames),
        "n_bands": int(n_bands),
        "code_max_abs_cross_correlation": float(np.max(np.abs(offdiag))),
        "per_band_rms_max_abs_error": rms_error,
        "pre_normalization_gram_condition": float(np.linalg.cond(packet["pre_normalization_gram"])),
        "post_normalization_gram_condition": float(np.linalg.cond(packet["post_normalization_gram"])),
        "observation_data_used_for_whitening": False,
        "promotion_status": "CANDIDATE_ONLY",
    }
