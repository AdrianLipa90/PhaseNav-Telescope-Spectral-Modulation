"""Fail-closed adapters from V18 observational data to current receiver contracts."""
from __future__ import annotations

import numpy as np

from phasenav_telescope.observational_contract_v18 import ObservationalSpectralContract


def conservative_good_channel_mask(contract: ObservationalSpectralContract) -> np.ndarray:
    """Return a static [bands] mask compatible with the current V12 joint receiver.

    A channel is admitted only if it is valid in every exposure/ensemble member.
    This deliberately sacrifices channels rather than hiding time-dependent bad
    pixels from a receiver whose current good-mask interface is one-dimensional.
    """
    c = contract.validate()
    if c.bad_pixel_mask is None:
        return np.ones(c.n_bands, dtype=bool)
    bad = np.asarray(c.bad_pixel_mask, dtype=bool)
    reduce_axes = tuple(range(bad.ndim - 1))
    good = ~np.any(bad, axis=reduce_axes)
    if good.shape != (c.n_bands,):
        raise ValueError("failed to reduce observational mask to band axis")
    if int(np.sum(good)) < 8:
        raise ValueError("fewer than eight universally good spectral channels remain")
    return good


def receiver_ready_observation(contract: ObservationalSpectralContract) -> tuple[np.ndarray, np.ndarray]:
    """Return one [T,B] observation plus conservative [B] good-channel mask.

    Ensemble contracts [N,T,B] require an explicit ensemble-selection policy and
    therefore fail loudly here instead of being silently flattened or averaged.
    """
    c = contract.validate()
    if c.flux.ndim != 2:
        raise ValueError("receiver-ready observation requires one [T,B] sequence")
    return np.asarray(c.flux, dtype=np.float64), conservative_good_channel_mask(c)


__all__ = ["conservative_good_channel_mask", "receiver_ready_observation"]
