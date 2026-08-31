from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .observational_contract_v18 import (
    ObservationalSpectralContract,
    make_observational_contract,
)
from .spectral_permutation_v23 import lossless_sort_spectral_axis

SCHEMA = "PHASENAV_TELESCOPE_JWST_X1DINTS_ADAPTER_V19"
DEFAULT_DO_NOT_USE_BIT = 1


def _column_names(table) -> tuple[str, ...]:
    dtype = getattr(table, "dtype", None)
    names = getattr(dtype, "names", None)
    if names:
        return tuple(str(x) for x in names)
    columns = getattr(table, "columns", None)
    colnames = getattr(columns, "names", None)
    if colnames:
        return tuple(str(x) for x in colnames)
    raise ValueError("x1dints table must expose named columns")


def _require_column(table, name: str) -> np.ndarray:
    names = _column_names(table)
    if name not in names:
        raise ValueError(f"x1dints table is missing required column {name}")
    return np.asarray(table[name])


def _optional_column(table, name: str):
    return np.asarray(table[name]) if name in _column_names(table) else None


def _common_wavelength_grid(
    wavelength_2d: np.ndarray,
    *,
    rtol: float,
    atol: float,
) -> tuple[np.ndarray, np.ndarray, dict]:
    wave = np.asarray(wavelength_2d, dtype=np.float64)
    if wave.ndim != 2 or wave.shape[0] < 1 or wave.shape[1] < 8:
        raise ValueError("JWST WAVELENGTH must have shape [integrations,bands]")

    finite_channel = np.all(np.isfinite(wave), axis=0)
    if int(np.sum(finite_channel)) < 8:
        raise ValueError("fewer than eight channels have finite wavelength in every integration")
    filtered = wave[:, finite_channel]
    reference = filtered[0].copy()
    if not np.allclose(filtered, reference[None, :], rtol=float(rtol), atol=float(atol)):
        delta = np.abs(filtered - reference[None, :])
        scale = np.maximum(np.abs(reference[None, :]), np.finfo(np.float64).tiny)
        raise ValueError(
            "JWST integration wavelength grids differ beyond tolerance; explicit resampling is required "
            f"(max_abs={float(np.max(delta))}, max_rel={float(np.max(delta / scale))})"
        )
    return reference, finite_channel, {
        "original_band_count": int(wave.shape[1]),
        "retained_band_count": int(np.sum(finite_channel)),
        "dropped_nonfinite_wavelength_channels": int(np.sum(~finite_channel)),
        "wavelength_grid_rtol": float(rtol),
        "wavelength_grid_atol": float(atol),
    }


def jwst_x1dints_table_contract(
    table,
    *,
    instrument: str | None = None,
    do_not_use_bit: int = DEFAULT_DO_NOT_USE_BIT,
    wavelength_rtol: float = 1e-10,
    wavelength_atol: float = 0.0,
    sort_wavelength: bool = True,
    provenance: dict[str, Any] | None = None,
) -> ObservationalSpectralContract:
    """Convert a current JWST TSOMultiSpecModel EXTRACT1D table to V18.

    The current x1dints layout stores one integration per row and 2-D spectral
    columns. V19 requires INT_NUM, WAVELENGTH, FLUX, FLUX_ERROR and DQ.
    Wavelength grids must already agree across integrations. When requested,
    V23 applies one stable lossless spectral permutation to wavelength, flux,
    uncertainty and DQ; no interpolation or resampling is performed.
    """
    if int(do_not_use_bit) <= 0:
        raise ValueError("do_not_use_bit must be a positive integer bit mask")

    int_num = np.asarray(_require_column(table, "INT_NUM"), dtype=np.int64)
    wave = np.asarray(_require_column(table, "WAVELENGTH"), dtype=np.float64)
    flux = np.asarray(_require_column(table, "FLUX"), dtype=np.float64)
    error = np.asarray(_require_column(table, "FLUX_ERROR"), dtype=np.float64)
    dq = np.asarray(_require_column(table, "DQ"))

    if wave.ndim != 2 or flux.shape != wave.shape or error.shape != wave.shape or dq.shape != wave.shape:
        raise ValueError("JWST WAVELENGTH/FLUX/FLUX_ERROR/DQ must share shape [integrations,bands]")
    if int_num.ndim != 1 or int_num.size != wave.shape[0]:
        raise ValueError("JWST INT_NUM must have one value per integration")
    if len(np.unique(int_num)) != int_num.size:
        raise ValueError("JWST INT_NUM values must be unique within the selected EXTRACT1D table")

    wavelength, finite_channel, grid_receipt = _common_wavelength_grid(
        wave,
        rtol=float(wavelength_rtol),
        atol=float(wavelength_atol),
    )
    flux = flux[:, finite_channel]
    error = error[:, finite_channel]
    dq = dq[:, finite_channel]

    permutation_receipt = None
    if bool(sort_wavelength):
        wavelength, (flux, error, dq), permutation_receipt = lossless_sort_spectral_axis(
            wavelength,
            flux,
            error,
            dq,
            ascending=True,
        )

    bad = (dq.astype(np.uint64) & np.uint64(int(do_not_use_bit))) != 0
    bad |= ~np.isfinite(flux)
    bad |= ~np.isfinite(error) | (error <= 0.0)

    safe_flux = flux.copy()
    safe_flux[bad & ~np.isfinite(safe_flux)] = 0.0

    valid_error = np.isfinite(error) & (error > 0.0) & ~bad
    if not np.any(valid_error):
        raise ValueError("JWST FLUX_ERROR has no valid unmasked samples")
    safe_error = error.copy()
    error_fill = float(np.max(error[valid_error]))
    safe_error[~np.isfinite(safe_error) | (safe_error <= 0.0)] = error_fill
    variance = safe_error * safe_error

    timestamp_mode = "INT_NUM"
    timestamps = int_num.astype(np.float64)
    for name in ("MID_TIME_MJD", "MID_TDB"):
        candidate = _optional_column(table, name)
        if candidate is not None:
            candidate = np.asarray(candidate, dtype=np.float64)
            if candidate.shape == (wave.shape[0],) and np.all(np.isfinite(candidate)):
                timestamps = candidate
                timestamp_mode = name
                break

    prov = {} if provenance is None else dict(provenance)
    prov.update(
        {
            "schema": SCHEMA,
            "source_layout": "JWST_TSOMultiSpecModel_EXTRACT1D_ROW_PER_INTEGRATION",
            "integration_numbers": [int(x) for x in int_num],
            "timestamp_mode": timestamp_mode,
            "do_not_use_bit": int(do_not_use_bit),
            "sort_wavelength": bool(sort_wavelength),
            "spectral_permutation": permutation_receipt,
            **grid_receipt,
        }
    )

    return make_observational_contract(
        safe_flux,
        wavelength,
        variance=variance,
        bad_pixel_mask=bad,
        timestamps=timestamps,
        instrument=instrument,
        axis_mode="TABLE_COLUMN",
        provenance=prov,
    )


def load_jwst_x1dints_contract(
    path: str | Path,
    *,
    extract_hdu: int | None = None,
    do_not_use_bit: int = DEFAULT_DO_NOT_USE_BIT,
    wavelength_rtol: float = 1e-10,
    wavelength_atol: float = 0.0,
    sort_wavelength: bool = True,
) -> ObservationalSpectralContract:
    """Load a current JWST x1dints FITS product without guessing among spectra.

    If more than one EXTRACT1D extension exists, ``extract_hdu`` is required so
    source/order selection is explicit.
    """
    try:
        from astropy.io import fits
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("JWST x1dints FITS loading requires optional astropy") from exc

    p = Path(path)
    with fits.open(p, memmap=True) as hdul:
        primary = hdul[0].header
        telescope = str(primary.get("TELESCOP", "")).strip().upper()
        if telescope and telescope != "JWST":
            raise ValueError(f"expected JWST FITS product, found TELESCOP={telescope}")

        candidates = [
            i for i, hdu in enumerate(hdul)
            if str(hdu.header.get("EXTNAME", "")).strip().upper() == "EXTRACT1D"
        ]
        if not candidates:
            raise ValueError("JWST x1dints product has no EXTRACT1D extension")
        if extract_hdu is None:
            if len(candidates) != 1:
                raise ValueError(
                    f"JWST product has {len(candidates)} EXTRACT1D extensions; select extract_hdu explicitly"
                )
            selected = candidates[0]
        else:
            selected = int(extract_hdu)
            if selected not in candidates:
                raise ValueError("selected extract_hdu is not an EXTRACT1D extension")

        table = hdul[selected].data
        header = hdul[selected].header
        provenance = {
            "path": str(p),
            "extract_hdu": int(selected),
            "telescope": telescope or "JWST",
            "instrument": str(primary.get("INSTRUME", header.get("INSTRUME", ""))),
            "exp_type": str(primary.get("EXP_TYPE", header.get("EXP_TYPE", ""))),
            "cal_ver": str(primary.get("CAL_VER", "")),
            "product_type": "x1dints",
        }
        instrument = provenance["instrument"] or None
        return jwst_x1dints_table_contract(
            table,
            instrument=instrument,
            do_not_use_bit=int(do_not_use_bit),
            wavelength_rtol=float(wavelength_rtol),
            wavelength_atol=float(wavelength_atol),
            sort_wavelength=bool(sort_wavelength),
            provenance=provenance,
        )


__all__ = [
    "SCHEMA",
    "DEFAULT_DO_NOT_USE_BIT",
    "jwst_x1dints_table_contract",
    "load_jwst_x1dints_contract",
]
