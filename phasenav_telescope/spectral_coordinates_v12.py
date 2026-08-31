from __future__ import annotations

import numpy as np

from .core import T36, SpectralInputError
from .modulation import gaussian_phase_windows

SCHEMA = "PHASENAV_TELESCOPE_POLAR_T36_SPECTRAL_COORDINATES_V12"
_EPS = np.finfo(np.float64).eps


def gaussian_spectral_polar_factors(n_bands: int) -> tuple[np.ndarray, np.ndarray]:
    """Factor the existing Gaussian T36 map as W = A Q.

    W is the unchanged Gaussian phase-window map with shape (36, bands).
    A=(W W^T)^(1/2) is a positive 36x36 channel metric and Q has
    orthonormal rows.  The factorization is evaluated through the unique
    full-row-rank polar factor using an SVD, avoiding explicit inversion of
    the ill-conditioned Gram matrix.
    """
    W = gaussian_phase_windows(int(n_bands))
    if W.shape[0] != T36 or not np.all(np.isfinite(W)):
        raise SpectralInputError("invalid Gaussian T36 spectral map")

    U, singular, Vh = np.linalg.svd(W, full_matrices=False)
    if singular.size != T36 or not np.all(np.isfinite(singular)):
        raise SpectralInputError("invalid singular spectrum for Gaussian T36 map")
    rank_floor = 64.0 * _EPS * float(singular[0])
    if float(singular[-1]) <= rank_floor:
        raise SpectralInputError("Gaussian T36 map is numerically rank deficient")

    metric_sqrt = (U * singular[None, :]) @ U.T
    orthonormal_embedding = U @ Vh

    if not np.all(np.isfinite(metric_sqrt)) or not np.all(np.isfinite(orthonormal_embedding)):
        raise SpectralInputError("non-finite polar T36 factors")
    return metric_sqrt, orthonormal_embedding


def stable_t36_coordinates(coefficients: np.ndarray, n_bands: int) -> np.ndarray:
    """Map Gaussian channel coefficients into stable orthonormal T36 coordinates."""
    c = np.asarray(coefficients, dtype=np.float64)
    if c.ndim < 1 or c.shape[-1] != T36 or not np.all(np.isfinite(c)):
        raise SpectralInputError("coefficients must be finite with last dimension 36")
    metric_sqrt, _ = gaussian_spectral_polar_factors(int(n_bands))
    return c @ metric_sqrt


def spectrum_from_stable_t36(stable_coordinates: np.ndarray, n_bands: int) -> np.ndarray:
    """Synthesize spectrum from stable coordinates using the orthonormal row embedding."""
    d = np.asarray(stable_coordinates, dtype=np.float64)
    if d.ndim < 1 or d.shape[-1] != T36 or not np.all(np.isfinite(d)):
        raise SpectralInputError("stable coordinates must be finite with last dimension 36")
    _, Q = gaussian_spectral_polar_factors(int(n_bands))
    return d @ Q


def spectrum_via_polar_gaussian_map(coefficients: np.ndarray, n_bands: int) -> np.ndarray:
    """Exact reparameterization of coefficients @ gaussian_phase_windows(n_bands)."""
    d = stable_t36_coordinates(coefficients, int(n_bands))
    return spectrum_from_stable_t36(d, int(n_bands))


def stable_t36_from_spectrum(spectrum: np.ndarray, n_bands: int) -> np.ndarray:
    """Project a spectrum onto the orthonormal T36 row-space coordinates."""
    y = np.asarray(spectrum, dtype=np.float64)
    if y.ndim < 1 or y.shape[-1] != int(n_bands) or not np.all(np.isfinite(y)):
        raise SpectralInputError("spectrum must be finite with last dimension n_bands")
    _, Q = gaussian_spectral_polar_factors(int(n_bands))
    return y @ Q.T


def polar_factorization_receipt(n_bands: int = 256) -> dict:
    W = gaussian_phase_windows(int(n_bands))
    A, Q = gaussian_spectral_polar_factors(int(n_bands))
    gram = W @ W.T
    qgram = Q @ Q.T
    scale = max(float(np.linalg.norm(W)), np.finfo(np.float64).tiny)
    eig = np.linalg.eigvalsh(A)
    return {
        "schema": SCHEMA,
        "n_bands": int(n_bands),
        "vector_dimension": T36,
        "legacy_forward_changed": False,
        "factorization": "W = A Q, A=(W W^T)^(1/2), Q Q^T=I",
        "factorization_relative_residual": float(np.linalg.norm(W - A @ Q) / scale),
        "orthonormality_relative_residual": float(np.linalg.norm(qgram - np.eye(T36)) / np.sqrt(T36)),
        "metric_symmetry_relative_residual": float(
            np.linalg.norm(A - A.T) / max(float(np.linalg.norm(A)), np.finfo(np.float64).tiny)
        ),
        "metric_min_eigenvalue": float(eig[0]),
        "legacy_gram_condition": float(np.linalg.cond(gram)),
        "stable_coordinate_gram_condition": float(np.linalg.cond(qgram)),
        "promotion_status": "CANDIDATE_ONLY",
        "claim_boundary": "V12 is an exact coordinate factorization of the existing Gaussian T36 spectral map; it adds a stable analysis representation while preserving the Telescope forward signal.",
    }
