from __future__ import annotations

import numpy as np

from .core import SpectralInputError
from .instrument import (
    SpectrographProfile,
    calibrated_dynamic_basis,
    calibrated_templates,
    spectral_lsf,
)

SCHEMA = "PHASENAV_TELESCOPE_JOINT_RECONSTRUCTION_V12"


def polynomial_nuisance_basis(
    n_bands: int,
    profile: SpectrographProfile,
    degree: int = 2,
) -> np.ndarray:
    """Return the declared continuum nuisance space after the spectral LSF.

    Temporal memory mixes the per-frame polynomial coefficients but does not
    enlarge this spectral subspace, so the nuisance coefficients remain free
    per frame while the spectral basis is propagated through the LSF.
    """
    profile.validate()
    if n_bands < 8 or degree < 0 or degree > 5:
        raise SpectralInputError("invalid V12 nuisance-basis configuration")
    u = np.linspace(-1.0, 1.0, int(n_bands), dtype=np.float64)
    raw = np.vander(u, N=int(degree) + 1, increasing=True)
    propagated = spectral_lsf(raw.T, profile.lsf_sigma_px).T
    if not np.all(np.isfinite(propagated)):
        raise SpectralInputError("non-finite V12 nuisance basis")
    return propagated


def joint_source_design(
    templates: np.ndarray,
    codes: np.ndarray,
    modulation_depth: float,
    profile: SpectrographProfile,
) -> np.ndarray:
    """Build one source column from static plus coded dynamic information."""
    t = np.asarray(templates, dtype=np.float64)
    c = np.asarray(codes, dtype=np.float64)
    if t.ndim != 2 or c.ndim != 3:
        raise SpectralInputError("templates/codes must be rank-2/rank-3")
    if c.shape[0] != t.shape[0] or c.shape[2] != t.shape[1]:
        raise SpectralInputError("templates/codes dimensions disagree")
    static = calibrated_templates(t, profile)[:, None, :]
    dynamic = calibrated_dynamic_basis(t, c, float(modulation_depth), profile)
    design = static + dynamic
    if not np.all(np.isfinite(design)):
        raise SpectralInputError("non-finite V12 source design")
    return design


def estimate_joint_source_amplitudes(
    observation: np.ndarray,
    source_design: np.ndarray,
    nuisance_basis: np.ndarray,
    good_mask: np.ndarray | None = None,
    *,
    condition_max: float = 1e10,
    return_receipt: bool = False,
):
    """Estimate global source amplitudes while profiling per-frame nuisance.

    The model is

        y_t = S_t a + D c_t + epsilon_t,

    where ``a`` is shared by all frames and ``c_t`` is an unconstrained
    nuisance vector for each frame.  Frisch-Waugh-Lovell residualization is
    performed against ``D`` before the global source normal equations are
    accumulated.  No detector-variance oracle or hidden simulator state is
    used.
    """
    y = np.asarray(observation, dtype=np.float64)
    s = np.asarray(source_design, dtype=np.float64)
    d = np.asarray(nuisance_basis, dtype=np.float64)
    if y.ndim != 2 or not np.all(np.isfinite(y)):
        raise SpectralInputError("observation must be a finite frame-by-band array")
    if s.ndim != 3 or s.shape[1:] != y.shape or not np.all(np.isfinite(s)):
        raise SpectralInputError("source_design must have shape (sources,frames,bands)")
    if d.ndim != 2 or d.shape[0] != y.shape[1] or not np.all(np.isfinite(d)):
        raise SpectralInputError("nuisance_basis must have shape (bands,nuisance_dim)")
    if s.shape[0] < 1 or d.shape[1] < 1:
        raise SpectralInputError("V12 requires source and nuisance columns")

    if good_mask is None:
        good = np.ones(y.shape[1], dtype=bool)
    else:
        good = np.asarray(good_mask, dtype=bool)
        if good.shape != (y.shape[1],):
            raise SpectralInputError("good_mask must have shape (bands,)")
    if int(np.sum(good)) <= d.shape[1] + s.shape[0]:
        raise SpectralInputError("insufficient good channels for V12 joint fit")

    yg = y[:, good]
    dg = d[good]
    # (frames, good_bands, sources)
    xg = np.transpose(s[:, :, good], (1, 2, 0))

    nuisance_gram = dg.T @ dg
    nuisance_condition = float(np.linalg.cond(nuisance_gram))
    if not np.isfinite(nuisance_condition) or nuisance_condition > float(condition_max):
        raise SpectralInputError("V12 nuisance basis is ill-conditioned")
    nuisance_pinv = np.linalg.solve(nuisance_gram, dg.T)

    nuisance_y = yg @ nuisance_pinv.T
    y_res = yg - nuisance_y @ dg.T
    nuisance_x = np.einsum("kg,tgs->tks", nuisance_pinv, xg, optimize=True)
    x_res = xg - np.einsum("gk,tks->tgs", dg, nuisance_x, optimize=True)

    source_gram = np.einsum("tgi,tgj->ij", x_res, x_res, optimize=True)
    rhs = np.einsum("tgi,tg->i", x_res, y_res, optimize=True)
    source_condition = float(np.linalg.cond(source_gram))
    if not np.isfinite(source_condition) or source_condition > float(condition_max):
        raise SpectralInputError("V12 source normal matrix is ill-conditioned")
    amplitudes = np.linalg.solve(source_gram, rhs)
    if not np.all(np.isfinite(amplitudes)):
        raise SpectralInputError("non-finite V12 source amplitudes")

    if not return_receipt:
        return amplitudes
    return amplitudes, {
        "schema": SCHEMA,
        "n_frames": int(y.shape[0]),
        "n_bands": int(y.shape[1]),
        "n_sources": int(s.shape[0]),
        "nuisance_dim": int(d.shape[1]),
        "good_channels": int(np.sum(good)),
        "source_normal_condition": source_condition,
        "nuisance_normal_condition": nuisance_condition,
        "variance_oracle_used": False,
        "hidden_simulator_metadata_used": False,
        "method": "FRISCH_WAUGH_LOVELL_JOINT_SOURCE_NUISANCE",
    }
