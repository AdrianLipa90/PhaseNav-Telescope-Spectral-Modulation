from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = "PHASENAV_TELESCOPE_OBSERVATIONAL_CONTRACT_V18"
_AXIS_MODES = {"PROVIDED", "LINEAR_WCS", "LOG10_WAVELENGTH", "TABLE_COLUMN"}


@dataclass(frozen=True)
class ObservationalSpectralContract:
    """Normalized observational spectroscopy contract.

    Flux is stored as [time,bands] or [ensemble,time,bands].  A one-dimensional
    input spectrum is normalized to a single exposure [1,bands].  Variance and
    bad-pixel masks, when present, are broadcast to the full flux shape so that
    downstream receivers do not need instrument-specific broadcasting rules.
    """

    flux: np.ndarray
    wavelength: np.ndarray
    variance: np.ndarray | None = None
    bad_pixel_mask: np.ndarray | None = None
    timestamps: np.ndarray | None = None
    instrument: str | None = None
    axis_mode: str = "PROVIDED"
    provenance: dict[str, Any] | None = None

    @property
    def n_bands(self) -> int:
        return int(self.flux.shape[-1])

    @property
    def n_frames(self) -> int:
        return int(self.flux.shape[-2])

    @property
    def noise_model_status(self) -> str:
        return "KNOWN_OR_PROVIDED" if self.variance is not None else "ESTIMATED"

    def validate(self) -> "ObservationalSpectralContract":
        f = np.asarray(self.flux, dtype=np.float64)
        w = np.asarray(self.wavelength, dtype=np.float64)
        if f.ndim not in (2, 3):
            raise ValueError("normalized flux must be [T,B] or [N,T,B]")
        if f.shape[-1] < 8:
            raise ValueError("at least eight spectral bands are required")
        if w.ndim != 1 or w.size != f.shape[-1]:
            raise ValueError("wavelength must match the band axis")
        if not np.all(np.isfinite(f)) or not np.all(np.isfinite(w)):
            raise ValueError("non-finite observational flux/wavelength")
        dw = np.diff(w)
        if not (np.all(dw > 0.0) or np.all(dw < 0.0)):
            raise ValueError("wavelength axis must be strictly monotonic")
        if self.axis_mode not in _AXIS_MODES:
            raise ValueError("unsupported observational wavelength axis mode")
        if self.variance is not None:
            v = np.asarray(self.variance, dtype=np.float64)
            if v.shape != f.shape or np.any(v <= 0.0) or not np.all(np.isfinite(v)):
                raise ValueError("variance must be finite, positive and match normalized flux")
        if self.bad_pixel_mask is not None:
            m = np.asarray(self.bad_pixel_mask, dtype=bool)
            if m.shape != f.shape:
                raise ValueError("bad-pixel mask must match normalized flux")
        if self.timestamps is not None:
            ts = np.asarray(self.timestamps, dtype=np.float64)
            expected = (f.shape[-2],) if f.ndim == 2 else f.shape[:-1]
            if ts.shape != expected or not np.all(np.isfinite(ts)):
                raise ValueError("timestamps must match the normalized time axis")
        return self


def _normalize_flux(flux: np.ndarray) -> np.ndarray:
    f = np.asarray(flux, dtype=np.float64)
    if f.ndim == 1:
        f = f[None, :]
    if f.ndim not in (2, 3):
        raise ValueError("flux must be [B], [T,B] or [N,T,B]")
    if not np.all(np.isfinite(f)):
        raise ValueError("flux contains NaN/Inf")
    return f


def _broadcast_optional(array, flux_shape, *, dtype, name: str):
    if array is None:
        return None
    a = np.asarray(array, dtype=dtype)
    try:
        out = np.broadcast_to(a, flux_shape).copy()
    except ValueError as exc:
        raise ValueError(f"{name} is not broadcast-compatible with flux") from exc
    return out


def make_observational_contract(
    flux,
    wavelength,
    *,
    variance=None,
    bad_pixel_mask=None,
    timestamps=None,
    instrument: str | None = None,
    axis_mode: str = "PROVIDED",
    provenance: dict[str, Any] | None = None,
) -> ObservationalSpectralContract:
    f = _normalize_flux(flux)
    v = _broadcast_optional(variance, f.shape, dtype=np.float64, name="variance")
    if v is not None and (np.any(v <= 0.0) or not np.all(np.isfinite(v))):
        raise ValueError("variance must be finite and positive")
    m = _broadcast_optional(bad_pixel_mask, f.shape, dtype=bool, name="bad_pixel_mask")
    contract = ObservationalSpectralContract(
        flux=f,
        wavelength=np.asarray(wavelength, dtype=np.float64),
        variance=v,
        bad_pixel_mask=m,
        timestamps=None if timestamps is None else np.asarray(timestamps, dtype=np.float64),
        instrument=instrument,
        axis_mode=str(axis_mode),
        provenance=None if provenance is None else dict(provenance),
    )
    return contract.validate()


def linear_wavelength_axis(n_bands: int, *, crval: float, cdelt: float, crpix: float = 1.0) -> np.ndarray:
    n = int(n_bands)
    vals = np.asarray([crval, cdelt, crpix], dtype=np.float64)
    if n < 1 or not np.all(np.isfinite(vals)) or float(cdelt) == 0.0:
        raise ValueError("invalid linear wavelength WCS")
    pixel = np.arange(n, dtype=np.float64) + 1.0
    axis = float(crval) + (pixel - float(crpix)) * float(cdelt)
    if not np.all(np.isfinite(axis)):
        raise ValueError("non-finite linear wavelength axis")
    return axis


def log10_wavelength_axis(n_bands: int, *, coeff0: float, coeff1: float) -> np.ndarray:
    n = int(n_bands)
    vals = np.asarray([coeff0, coeff1], dtype=np.float64)
    if n < 1 or not np.all(np.isfinite(vals)) or float(coeff1) == 0.0:
        raise ValueError("invalid log10 wavelength coefficients")
    exponent = float(coeff0) + float(coeff1) * np.arange(n, dtype=np.float64)
    axis = np.power(10.0, exponent)
    if not np.all(np.isfinite(axis)):
        raise ValueError("non-finite log10 wavelength axis")
    return axis


def variance_from_inverse_variance(inverse_variance) -> tuple[np.ndarray, np.ndarray]:
    ivar = np.asarray(inverse_variance, dtype=np.float64)
    valid = np.isfinite(ivar) & (ivar > 0.0)
    if not np.any(valid):
        raise ValueError("inverse variance has no valid positive samples")
    variance = np.ones_like(ivar, dtype=np.float64)
    variance[valid] = 1.0 / ivar[valid]
    # Invalid inverse-variance samples are masked; their finite placeholder
    # variance is never authoritative for a receiver that respects the mask.
    variance[~valid] = float(np.max(variance[valid]))
    return variance, ~valid


def load_fits_observational_contract(
    path: str | Path,
    *,
    flux_hdu=0,
    wavelength=None,
    variance_hdu=None,
    inverse_variance_hdu=None,
    mask_hdu=None,
    timestamps=None,
    instrument: str | None = None,
    axis_mode: str = "AUTO",
) -> ObservationalSpectralContract:
    """Load an image-HDU observational contract with explicit axis semantics.

    AUTO recognizes SDSS-style COEFF0/COEFF1 logarithmic wavelength headers,
    otherwise uses linear CRVAL1/CDELT1/CRPIX1 WCS.  Table-column ingestion is
    intentionally separate from this image-HDU loader so incompatible FITS
    layouts fail loudly rather than being guessed.
    """
    try:
        from astropy.io import fits
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("FITS loading requires optional astropy") from exc

    if variance_hdu is not None and inverse_variance_hdu is not None:
        raise ValueError("provide variance_hdu or inverse_variance_hdu, not both")

    p = Path(path)
    with fits.open(p, memmap=True) as hdul:
        flux = np.asarray(hdul[flux_hdu].data, dtype=np.float64)
        if flux.dtype.fields is not None:
            raise ValueError("binary-table FITS requires an explicit table-column adapter")
        normalized_flux = _normalize_flux(flux)
        n_bands = normalized_flux.shape[-1]
        header = hdul[flux_hdu].header

        resolved_mode = str(axis_mode).upper()
        if wavelength is None:
            if resolved_mode == "AUTO":
                resolved_mode = "LOG10_WAVELENGTH" if ("COEFF0" in header and "COEFF1" in header) else "LINEAR_WCS"
            if resolved_mode == "LOG10_WAVELENGTH":
                wavelength = log10_wavelength_axis(
                    n_bands, coeff0=float(header["COEFF0"]), coeff1=float(header["COEFF1"])
                )
            elif resolved_mode == "LINEAR_WCS":
                if "CRVAL1" not in header:
                    raise ValueError("linear FITS wavelength axis requires CRVAL1")
                cdelt = header.get("CDELT1", header.get("CD1_1"))
                if cdelt is None:
                    raise ValueError("linear FITS wavelength axis requires CDELT1 or CD1_1")
                wavelength = linear_wavelength_axis(
                    n_bands,
                    crval=float(header["CRVAL1"]),
                    cdelt=float(cdelt),
                    crpix=float(header.get("CRPIX1", 1.0)),
                )
            else:
                raise ValueError("AUTO wavelength resolution supports LINEAR_WCS or LOG10_WAVELENGTH")
        else:
            resolved_mode = "PROVIDED" if resolved_mode == "AUTO" else resolved_mode

        variance = None
        derived_mask = None
        if variance_hdu is not None:
            variance = np.asarray(hdul[variance_hdu].data, dtype=np.float64)
        elif inverse_variance_hdu is not None:
            variance, derived_mask = variance_from_inverse_variance(hdul[inverse_variance_hdu].data)

        mask = np.asarray(hdul[mask_hdu].data, dtype=bool) if mask_hdu is not None else None
        if derived_mask is not None:
            mask = derived_mask if mask is None else (np.asarray(mask, dtype=bool) | derived_mask)

        provenance = {
            "path": str(p),
            "flux_hdu": str(flux_hdu),
            "variance_hdu": None if variance_hdu is None else str(variance_hdu),
            "inverse_variance_hdu": None if inverse_variance_hdu is None else str(inverse_variance_hdu),
            "mask_hdu": None if mask_hdu is None else str(mask_hdu),
            "axis_mode": resolved_mode,
            "header_origin": str(header.get("ORIGIN", "")),
            "header_telescope": str(header.get("TELESCOP", "")),
            "header_instrument": str(header.get("INSTRUME", "")),
        }

    return make_observational_contract(
        normalized_flux,
        wavelength,
        variance=variance,
        bad_pixel_mask=mask,
        timestamps=timestamps,
        instrument=instrument or provenance["header_instrument"] or None,
        axis_mode=resolved_mode,
        provenance=provenance,
    )
