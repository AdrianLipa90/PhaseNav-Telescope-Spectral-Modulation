"""Montgomery--Dyson phase-spectroscopy diagnostics for telescope readout.

Candidate downstream analysis only. The module does not modify the telescope
forward model, reconstruction, frozen holdouts, or Vector Schema V2.
"""
from __future__ import annotations
import math
from typing import Iterable
import numpy as np

TAU = 2.0 * math.pi
DOMAIN_ROLE = "TELESCOPE_RECEIVER_READOUT"


def _finite_1d(values: Iterable[float], minimum: int = 1) -> np.ndarray:
    x = np.asarray(list(values), dtype=float).reshape(-1)
    if x.size < minimum or not np.all(np.isfinite(x)):
        raise ValueError("finite 1D input with sufficient length required")
    return x


def mean_spacing_unfold(values: Iterable[float]) -> np.ndarray:
    x = np.sort(_finite_1d(values, 2))
    gaps = np.diff(x)
    if np.any(gaps <= 0.0):
        raise ValueError("values must be distinct")
    return (x - x[0]) / float(np.mean(gaps))


def phase_coordinates(values: Iterable[float]) -> np.ndarray:
    return TAU * mean_spacing_unfold(values)


receiver_line_phase_coordinates = phase_coordinates


def riemann_von_mangoldt_smooth_count(gamma: Iterable[float]) -> np.ndarray:
    g = _finite_1d(gamma)
    if np.any(g <= 0.0):
        raise ValueError("gamma must be positive")
    x = g / TAU
    return x * np.log(x) - x + 7.0 / 8.0


def riemann_zero_phase_coordinates(gamma: Iterable[float]) -> np.ndarray:
    g = np.sort(_finite_1d(gamma, 2))
    return TAU * riemann_von_mangoldt_smooth_count(g)


def forced_pair_correlation_phase(delta_phi):
    """Hardy--CAR forced sinc-square pair law in phase coordinates."""
    d = np.asarray(delta_phi, dtype=float)
    if not np.all(np.isfinite(d)):
        raise ValueError("delta_phi must be finite")
    return 1.0 - np.sinc(d / TAU) ** 2


def gue_pair_correlation_phase(delta_phi):
    """Backward-compatible external-name alias for the forced pair law."""
    return forced_pair_correlation_phase(delta_phi)


def spectral_form_factor(phases: Iterable[float], modes: Iterable[float]) -> np.ndarray:
    """Raw phase coherence |mean exp(i*tau*Phi)|^2."""
    p = _finite_1d(phases)
    m = _finite_1d(modes)
    return np.abs(np.mean(np.exp(1j * np.outer(m, p)), axis=1)) ** 2


def normalized_spectral_form_factor(phases: Iterable[float], modes: Iterable[float]) -> np.ndarray:
    """Finite pair-power normalization N*|mean exp(i*tau*Phi)|^2."""
    p = _finite_1d(phases)
    return p.size * spectral_form_factor(p, modes)


def forced_form_factor_target(modes: Iterable[float]) -> np.ndarray:
    """Hardy--CAR forced microscopic ramp/plateau S(tau)=min(|tau|,1)."""
    m = _finite_1d(modes)
    return np.minimum(np.abs(m), 1.0)


def _primes_up_to(limit: int) -> list[int]:
    if limit < 2:
        return []
    sieve = bytearray(b"\x01") * (limit + 1)
    sieve[:2] = b"\x00\x00"
    for p in range(2, int(limit**0.5) + 1):
        if sieve[p]:
            sieve[p*p:limit+1:p] = b"\x00" * (((limit-p*p)//p)+1)
    return [i for i in range(2, limit + 1) if sieve[i]]


def prime_power_carriers(cutoff: int):
    if int(cutoff) != cutoff or cutoff < 2:
        raise ValueError("cutoff must be integer >= 2")
    rows = []
    for p in _primes_up_to(cutoff):
        q, m = p, 1
        while q <= cutoff:
            rows.append((p, m, q, m * math.log(p), math.log(p) / math.sqrt(q)))
            if q > cutoff // p:
                break
            q *= p
            m += 1
    return tuple(sorted(rows, key=lambda r: (r[2], r[0], r[1])))


def prime_power_signal(t: Iterable[float], *, cutoff: int, sigma: float = 0.0, phase_offsets=None):
    tt = _finite_1d(t)
    if not math.isfinite(sigma) or sigma < 0.0:
        raise ValueError("sigma must be finite and non-negative")
    rows = prime_power_carriers(cutoff)
    omega = np.array([r[3] for r in rows], dtype=float)
    weight = np.array([r[4] for r in rows], dtype=float)
    weight *= np.exp(-0.5 * (sigma * omega) ** 2)
    phase = np.zeros_like(omega) if phase_offsets is None else _finite_1d(phase_offsets)
    if phase.size != omega.size:
        raise ValueError("phase_offsets length mismatch")
    return -(np.cos(np.outer(tt, omega) + phase) @ weight) / math.pi


def phase_scrambled_prime_power_signal(t: Iterable[float], *, cutoff: int, sigma: float = 0.0, seed: int = 0):
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0.0, TAU, len(prime_power_carriers(cutoff)))
    return prime_power_signal(t, cutoff=cutoff, sigma=sigma, phase_offsets=phase)
