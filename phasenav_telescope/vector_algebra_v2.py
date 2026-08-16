from __future__ import annotations

import numpy as np

from .core import T36, SpectralInputError
from .half_duality_v8a import interleaved_pairs, validate_pairing

PAIR_COUNT = T36 // 2
_SQRT2 = np.sqrt(2.0)


def _field(field: np.ndarray) -> np.ndarray:
    f = np.asarray(field, dtype=np.complex128)
    if f.ndim != 2 or f.shape[1] != T36 or not np.all(np.isfinite(f)):
        raise SpectralInputError("field must be finite with shape (frames,36)")
    return f


def pair_analysis(field: np.ndarray, pairs=None) -> tuple[np.ndarray, np.ndarray]:
    """Unitary pair transform F -> (S,A) for a perfect matching."""
    f = _field(field)
    p = validate_pairing(interleaved_pairs() if pairs is None else pairs)
    s = np.stack([(f[:, a] + f[:, b]) / _SQRT2 for a, b in p], axis=1)
    a = np.stack([(f[:, a] - f[:, b]) / _SQRT2 for a, b in p], axis=1)
    return s, a


def pair_synthesis(symmetric: np.ndarray, antisymmetric: np.ndarray, pairs=None) -> np.ndarray:
    """Inverse unitary transform (S,A) -> F."""
    s = np.asarray(symmetric, dtype=np.complex128)
    a = np.asarray(antisymmetric, dtype=np.complex128)
    if s.shape != a.shape or s.ndim != 2 or s.shape[1] != PAIR_COUNT:
        raise SpectralInputError("symmetric and antisymmetric arrays must have shape (frames,18)")
    if not np.all(np.isfinite(s)) or not np.all(np.isfinite(a)):
        raise SpectralInputError("pair-basis arrays must be finite")
    p = validate_pairing(interleaved_pairs() if pairs is None else pairs)
    out = np.empty((s.shape[0], T36), dtype=np.complex128)
    for k, (i, j) in enumerate(p):
        out[:, i] = (s[:, k] + a[:, k]) / _SQRT2
        out[:, j] = (s[:, k] - a[:, k]) / _SQRT2
    return out


def pair_swap(field: np.ndarray, pairs=None) -> np.ndarray:
    """Swap members of every complementary pair: X^2 = I."""
    f = _field(field)
    p = validate_pairing(interleaved_pairs() if pairs is None else pairs)
    out = f.copy()
    for i, j in p:
        out[:, i], out[:, j] = f[:, j], f[:, i]
    return out


def symmetric_projector(field: np.ndarray, pairs=None) -> np.ndarray:
    f = _field(field)
    return 0.5 * (f + pair_swap(f, pairs))


def antisymmetric_projector(field: np.ndarray, pairs=None) -> np.ndarray:
    f = _field(field)
    return 0.5 * (f - pair_swap(f, pairs))


def pair_inner_product(left: np.ndarray, right: np.ndarray) -> complex:
    l = _field(left).reshape(-1)
    r = _field(right).reshape(-1)
    return complex(np.vdot(l, r))


def algebra_receipt(field: np.ndarray, pairs=None) -> dict:
    f = _field(field)
    x = pair_swap(f, pairs)
    pp = symmetric_projector(f, pairs)
    pm = antisymmetric_projector(f, pairs)
    s, a = pair_analysis(f, pairs)
    reconstructed = pair_synthesis(s, a, pairs)
    eps = np.finfo(np.float64).eps
    scale = max(float(np.linalg.norm(f)), eps)
    return {
        "schema": "PHASENAV_VECTOR_ALGEBRA_V2_RECEIPT",
        "swap_involution_residual": float(np.linalg.norm(pair_swap(x, pairs) - f) / scale),
        "synthesis_residual": float(np.linalg.norm(reconstructed - f) / scale),
        "projector_sum_residual": float(np.linalg.norm((pp + pm) - f) / scale),
        "symmetric_idempotence_residual": float(np.linalg.norm(symmetric_projector(pp, pairs) - pp) / scale),
        "antisymmetric_idempotence_residual": float(np.linalg.norm(antisymmetric_projector(pm, pairs) - pm) / scale),
        "projector_orthogonality": float(abs(pair_inner_product(pp, pm)) / max(float(np.linalg.norm(pp) * np.linalg.norm(pm)), eps)),
        "norm_conservation_residual": float(abs((np.linalg.norm(s)**2 + np.linalg.norm(a)**2) - np.linalg.norm(f)**2) / max(np.linalg.norm(f)**2, eps)),
        "status": "EXACT_LINEAR_ALGEBRA_UP_TO_FLOATING_POINT",
    }


def algebra_contract() -> dict:
    return {
        "schema": "PHASENAV_VECTOR_ALGEBRA_V2",
        "space": "T36_CORE_WITH_18_COMPLEMENTARY_PAIRS",
        "operators": {
            "X": "pair member swap",
            "P_plus": "(I+X)/2",
            "P_minus": "(I-X)/2",
            "A_pair": "F -> (S,A)",
            "S_pair": "(S,A) -> F",
        },
        "laws": [
            "X^2 = I",
            "P_plus^2 = P_plus",
            "P_minus^2 = P_minus",
            "P_plus P_minus = 0",
            "P_plus + P_minus = I",
            "A_pair followed by S_pair = I",
            "X acts as +1 on S and -1 on A",
            "pair transform preserves the Hermitian norm",
        ],
        "scope": "linear operator algebra only; recurrence, arithmetic and instrument subvectors remain typed metrics",
    }
