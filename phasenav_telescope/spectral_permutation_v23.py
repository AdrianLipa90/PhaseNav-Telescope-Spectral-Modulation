from __future__ import annotations

import hashlib

import numpy as np

SCHEMA = "PHASENAV_TELESCOPE_LOSSLESS_SPECTRAL_PERMUTATION_V23"


def lossless_sort_spectral_axis(
    wavelength,
    *arrays,
    ascending: bool = True,
):
    """Sort spectral samples by one stable permutation without interpolation.

    Every supplied array must use wavelength as its final axis.  The same
    stable permutation is applied to all arrays, preserving dtype and every
    sample exactly.  Duplicate wavelength coordinates are rejected because
    their inverse ordering is ambiguous for provenance/reconstruction.
    """
    wave = np.asarray(wavelength, dtype=np.float64)
    if wave.ndim != 1 or wave.size < 8 or not np.all(np.isfinite(wave)):
        raise ValueError("wavelength must be a finite one-dimensional axis with at least eight samples")

    checked = []
    for index, array in enumerate(arrays):
        a = np.asarray(array)
        if a.ndim < 1 or a.shape[-1] != wave.size:
            raise ValueError(f"spectral array {index} must match wavelength on its final axis")
        checked.append(a)

    sort_index = np.argsort(wave, kind="stable")
    if not bool(ascending):
        sort_index = sort_index[::-1]
    sorted_wave = wave[sort_index]
    delta = np.diff(sorted_wave)
    if bool(ascending):
        if np.any(delta <= 0.0):
            raise ValueError("wavelength coordinates must be unique for a lossless spectral permutation")
    else:
        if np.any(delta >= 0.0):
            raise ValueError("wavelength coordinates must be unique for a lossless spectral permutation")

    inverse_index = np.empty_like(sort_index)
    inverse_index[sort_index] = np.arange(sort_index.size, dtype=sort_index.dtype)
    sorted_arrays = tuple(np.take(a, sort_index, axis=-1) for a in checked)

    index_bytes = np.asarray(sort_index, dtype="<i8").tobytes(order="C")
    receipt = {
        "schema": SCHEMA,
        "operation": "STABLE_SPECTRAL_PERMUTATION",
        "ascending": bool(ascending),
        "n_bands": int(wave.size),
        "identity_permutation": bool(np.array_equal(sort_index, np.arange(wave.size))),
        "interpolation_performed": False,
        "resampling_performed": False,
        "sample_values_modified": False,
        "sort_index": [int(x) for x in sort_index],
        "inverse_index": [int(x) for x in inverse_index],
        "sort_index_sha256_le_i64": hashlib.sha256(index_bytes).hexdigest(),
    }
    return sorted_wave, sorted_arrays, receipt


def restore_original_spectral_order(wavelength, arrays, receipt):
    """Restore the exact pre-V23 spectral order from a V23 receipt."""
    wave = np.asarray(wavelength, dtype=np.float64)
    inverse = np.asarray(receipt.get("inverse_index", ()), dtype=np.int64)
    if inverse.shape != (wave.size,):
        raise ValueError("V23 receipt inverse_index does not match wavelength length")
    restored_wave = wave[inverse]
    restored_arrays = tuple(np.take(np.asarray(a), inverse, axis=-1) for a in arrays)
    return restored_wave, restored_arrays


__all__ = [
    "SCHEMA",
    "lossless_sort_spectral_axis",
    "restore_original_spectral_order",
]
