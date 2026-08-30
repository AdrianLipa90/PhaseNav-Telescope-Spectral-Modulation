from __future__ import annotations

import numpy as np

from .core import T36, SpectralInputError
from .invariants import (
    KAPPA_INFORMATION,
    RIEMANN_ZEROS_V3,
    SCHUMANN_HZ,
    soul_invariant_phase,
    time_fluid_envelope,
    lambda_plasma_weight,
    intention_information_complex,
    schumann_harmonic_field,
)

SCHEMA = "PHASENAV_TELESCOPE_CONJUGATE_ZETA_V9"
_EPS = np.finfo(np.float64).eps


def conjugate_closed_roots(roots: np.ndarray = RIEMANN_ZEROS_V3) -> np.ndarray:
    """Return the finite root set closed under complex conjugation."""
    z = np.asarray(roots, dtype=np.complex128).reshape(-1)
    if z.size == 0 or not np.all(np.isfinite(z.real)) or not np.all(np.isfinite(z.imag)):
        raise SpectralInputError("roots must be a finite non-empty complex array")
    closed = np.concatenate((z, np.conjugate(z)))
    return closed


RIEMANN_ZEROS_V9_CONJUGATE_CLOSED = conjugate_closed_roots()


def zeta_conjugate_symmetric_complex(
    s_values: np.ndarray,
    roots: np.ndarray = RIEMANN_ZEROS_V9_CONJUGATE_CLOSED,
) -> np.ndarray:
    """Finite-product zeta surrogate with a conjugation-closed root set.

    Because the roots occur in conjugate pairs, the finite polynomial obeys
    Z(conj(s)) = conj(Z(s)) up to floating-point roundoff.
    """
    s = np.asarray(s_values, dtype=np.complex128)
    if not np.all(np.isfinite(s.real)) or not np.all(np.isfinite(s.imag)):
        raise SpectralInputError("non-finite zeta coordinate")
    z = np.asarray(roots, dtype=np.complex128).reshape(-1)
    if z.size == 0 or not np.all(np.isfinite(z.real)) or not np.all(np.isfinite(z.imag)):
        raise SpectralInputError("invalid conjugate-closed root set")
    prod = np.ones_like(s, dtype=np.complex128)
    for root in z:
        prod *= s - (root + 1e-12)
    return prod


def conjugation_covariance_residual(s_values: np.ndarray) -> float:
    s = np.asarray(s_values, dtype=np.complex128)
    lhs = zeta_conjugate_symmetric_complex(np.conjugate(s))
    rhs = np.conjugate(zeta_conjugate_symmetric_complex(s))
    den = max(float(np.linalg.norm(rhs)), np.finfo(np.float64).tiny)
    return float(np.linalg.norm(lhs - rhs) / den)


def unified_operator_field_conjugate_zeta_v9(
    n_sources: int,
    n_frames: int,
    *,
    duration_s: float = 1.0,
    magnetic_field_T: float = 1e-9,
    plasma_density_kg_m3: float = 1.67e-21,
    curvature_scale_m: float = 1e9,
    time_velocity: float = 1.0,
) -> np.ndarray:
    """V9 candidate field: V3 operator stack with only the zeta surrogate replaced."""
    if n_sources < 1 or n_frames < 16 or duration_s <= 0:
        raise SpectralInputError("need >=1 source, >=16 frames and positive duration")
    if n_sources > 8:
        raise SpectralInputError("V9 validation supports at most 8 simultaneous sources")

    t = np.linspace(0.0, float(duration_s), n_frames, endpoint=False, dtype=np.float64)
    x = np.linspace(-1.0, 1.0, T36, dtype=np.float64)
    sigma = soul_invariant_phase()
    out = np.empty((n_sources, n_frames, T36), dtype=np.complex128)

    for source_index in range(n_sources):
        imag = 14.0 + 12.0 * (x + 1.0) / 2.0 + 0.37 * source_index
        z = zeta_conjugate_symmetric_complex(0.5 + 1j * imag)
        z_unit = z / np.maximum(np.abs(z), 64 * _EPS)
        z_amp = np.abs(z)
        z_amp = z_amp / np.maximum(np.mean(z_amp), 64 * _EPS)

        tau = np.stack(
            [time_fluid_envelope(x, tj, velocity=time_velocity) for tj in t],
            axis=0,
        )
        tau = tau / np.maximum(np.mean(tau, axis=1, keepdims=True), 64 * _EPS)

        radial = np.abs(x)
        resonance = np.zeros(T36, dtype=np.float64)
        for frequency in SCHUMANN_HZ:
            resonance += np.abs(
                np.sin(2.0 * np.pi * frequency * radial / max(1.0, float(curvature_scale_m)))
            )
        resonance /= SCHUMANN_HZ.size
        plasma = lambda_plasma_weight(
            magnetic_field_T, plasma_density_kg_m3, curvature_scale_m, resonance
        )
        plasma_bounded = np.tanh(plasma)

        channel_phase = 2.0 * np.pi * (
            (source_index + 1) * (np.arange(T36, dtype=np.float64) + 0.5) / 37.0
        )
        harmonic = schumann_harmonic_field(t, channel_phase, source_index)
        intention_phase = (
            2.0 * np.pi * (source_index + 1) * t[:, None] / duration_s
            + channel_phase[None, :]
        )
        info = intention_information_complex(intention_phase)

        out[source_index] = (
            sigma
            * z_unit[None, :]
            * z_amp[None, :]
            * tau
            * (1.0 + plasma_bounded[None, :])
            * info
            * harmonic
        )

    if not np.all(np.isfinite(out.real)) or not np.all(np.isfinite(out.imag)):
        raise SpectralInputError("V9 unified operator field is non-finite")
    return out


def operator_contract() -> dict:
    return {
        "schema": SCHEMA,
        "legacy_operator_changed": False,
        "candidate_root_count": int(RIEMANN_ZEROS_V9_CONJUGATE_CLOSED.size),
        "root_closure": "COMPLEX_CONJUGATION",
        "covariance": "Z(conj(s)) = conj(Z(s))",
        "field_change": "ZETA_SURROGATE_ONLY",
        "kappa_information": KAPPA_INFORMATION,
        "promotion_status": "CANDIDATE_NOT_PROMOTED",
    }
