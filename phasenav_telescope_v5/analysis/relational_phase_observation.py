"""Typed relational phase/spectroscopy observation adapter.

This module adds a downstream analysis surface without changing the frozen 36D
core. It consumes declared observables and phase-response Jacobians and reports
local identifiability. It does not infer a physical phase source by itself.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class RelationalObservationError(ValueError):
    pass


@dataclass(frozen=True)
class RelationalSpectralObservable:
    frequency: float
    intensity: float
    phase: float
    linewidth: float
    coherence: float

    def as_vector(self) -> np.ndarray:
        vector = np.asarray(
            [
                self.frequency,
                self.intensity,
                self.phase,
                self.linewidth,
                self.coherence,
            ],
            dtype=float,
        )
        if not np.all(np.isfinite(vector)):
            raise RelationalObservationError("all spectral observables must be finite")
        if self.intensity < 0.0:
            raise RelationalObservationError("intensity must be >= 0")
        if self.linewidth < 0.0:
            raise RelationalObservationError("linewidth must be >= 0")
        if not 0.0 <= self.coherence <= 1.0:
            raise RelationalObservationError("coherence must lie in [0,1]")
        return vector


@dataclass(frozen=True)
class PhaseIdentifiability:
    observable_count: int
    phase_count: int
    required_cycle_rank: int
    jacobian_rank: int
    fisher_rank: int
    smallest_singular_value: float
    fully_identifiable: bool


def typed_relational_spectral_subspace(
    observable: RelationalSpectralObservable,
) -> dict[str, object]:
    """Return a typed five-coordinate subspace, not a replacement for T^36."""

    return {
        "schema": "PHASENAV_RELATIONAL_SPECTRAL_SUBSPACE_V0_1",
        "type": "relational_spectral_observation_5",
        "flatten_into_core_phase_36": False,
        "coordinates": (
            "frequency",
            "intensity",
            "phase",
            "linewidth",
            "coherence",
        ),
        "values": observable.as_vector(),
    }


def observable_phase_jacobian(
    plus_observables,
    minus_observables,
    phase_step: float,
) -> np.ndarray:
    """Central-difference Jacobian from matched +/- phase perturbations.

    Inputs have shape (phase_count, observable_count). The returned Jacobian has
    shape (observable_count, phase_count).
    """

    step = float(phase_step)
    if not np.isfinite(step) or step <= 0.0:
        raise RelationalObservationError("phase_step must be finite and > 0")

    plus = np.asarray(plus_observables, dtype=float)
    minus = np.asarray(minus_observables, dtype=float)
    if plus.ndim != 2 or plus.shape != minus.shape or plus.size == 0:
        raise RelationalObservationError(
            "plus/minus observables must be equal non-empty 2D arrays"
        )
    if not np.all(np.isfinite(plus)) or not np.all(np.isfinite(minus)):
        raise RelationalObservationError("perturbed observables must be finite")

    return ((plus - minus) / (2.0 * step)).T


def _matrix_rank(matrix: np.ndarray, rtol: float) -> int:
    if not np.isfinite(rtol) or rtol <= 0.0:
        raise RelationalObservationError("rtol must be finite and > 0")
    singular = np.linalg.svd(matrix, compute_uv=False)
    if singular.size == 0:
        return 0
    threshold = rtol * max(matrix.shape) * singular[0]
    return int(np.count_nonzero(singular > threshold))


def phase_identifiability(
    jacobian,
    *,
    cycle_rank: int,
    covariance=None,
    rtol: float = 1e-10,
) -> PhaseIdentifiability:
    """Evaluate whether the observable family resolves all declared loop phases."""

    j = np.asarray(jacobian, dtype=float)
    if j.ndim != 2 or j.shape[0] == 0 or j.shape[1] == 0:
        raise RelationalObservationError("jacobian must be a non-empty 2D array")
    if not np.all(np.isfinite(j)):
        raise RelationalObservationError("jacobian must be finite")
    if not isinstance(cycle_rank, int) or cycle_rank < 0:
        raise RelationalObservationError("cycle_rank must be a non-negative integer")
    if cycle_rank > j.shape[1]:
        raise RelationalObservationError(
            "cycle_rank cannot exceed declared phase-coordinate count"
        )

    if covariance is None:
        sigma = np.eye(j.shape[0], dtype=float)
    else:
        sigma = np.asarray(covariance, dtype=float)
        if sigma.shape != (j.shape[0], j.shape[0]):
            raise RelationalObservationError(
                "covariance shape must match observable count"
            )
        if not np.all(np.isfinite(sigma)):
            raise RelationalObservationError("covariance must be finite")
        if not np.allclose(sigma, sigma.T, rtol=0.0, atol=1e-12):
            raise RelationalObservationError("covariance must be symmetric")
        try:
            np.linalg.cholesky(sigma)
        except np.linalg.LinAlgError as exc:
            raise RelationalObservationError(
                "covariance must be positive definite"
            ) from exc

    rank_j = _matrix_rank(j, rtol)
    fisher = j.T @ np.linalg.solve(sigma, j)
    rank_f = _matrix_rank(fisher, rtol)
    singular = np.linalg.svd(j, compute_uv=False)
    smallest = float(singular[-1]) if singular.size else 0.0
    full = rank_j >= cycle_rank and rank_f >= cycle_rank

    return PhaseIdentifiability(
        observable_count=int(j.shape[0]),
        phase_count=int(j.shape[1]),
        required_cycle_rank=cycle_rank,
        jacobian_rank=rank_j,
        fisher_rank=rank_f,
        smallest_singular_value=smallest,
        fully_identifiable=full,
    )
