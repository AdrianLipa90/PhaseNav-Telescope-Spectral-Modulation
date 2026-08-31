from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from .observational_contract_v18 import (
    ObservationalSpectralContract,
    make_observational_contract,
)

SCHEMA = "PHASENAV_TELESCOPE_JWST_RATEINTS_ADAPTER_V21"
DEFAULT_DO_NOT_USE_BIT = 1


def _validate_aperture(aperture_rows, n_rows: int) -> tuple[int, int]:
    if not isinstance(aperture_rows, (tuple, list)) or len(aperture_rows) != 2:
        raise ValueError("aperture_rows must be a (start, stop) pair")
    start, stop = (int(aperture_rows[0]), int(aperture_rows[1]))
    if start < 0 or stop <= start or stop > int(n_rows):
        raise ValueError("aperture_rows are outside the rateints cross-dispersion axis")
    return start, stop


def _timestamp_from_int_times(table, n_frames: int):
    if table is None:
        return None, None
    names = tuple(str(x) for x in (getattr(getattr(table, "dtype", None), "names", None) or ()))
    candidates = (
        "int_mid_MJD_UTC",
        "INT_MID_MJD_UTC",
        "mid_time_mjd",
        "MID_TIME_MJD",
        "MJD-AVG",
    )
    for name in candidates:
        if name in names:
            values = np.asarray(table[name], dtype=np.float64)
            if values.shape == (int(n_frames),) and np.all(np.isfinite(values)):
                return values, name
    return None, None


def extract_rateints_aperture(
    sci,
    err,
    dq,
    aperture_rows,
    *,
    spectral_coordinate=None,
    timestamps=None,
    instrument: str | None = None,
    detector: str | None = None,
    do_not_use_bit: int = DEFAULT_DO_NOT_USE_BIT,
    minimum_valid_fraction: float = 1.0,
    provenance: dict[str, Any] | None = None,
) -> ObservationalSpectralContract:
    """Extract a time-by-detector-column observational background from rateints.

    Inputs follow the JWST CubeModel array convention [integration, y, x].
    The aperture is explicit and fixed across integrations.  Flux is summed
    along the cross-dispersion axis and independent ERR terms are propagated in
    quadrature.  No trace finding, background subtraction, resampling, or
    wavelength calibration is performed here.
    """
    science = np.asarray(sci, dtype=np.float64)
    error = np.asarray(err, dtype=np.float64)
    quality = np.asarray(dq)
    if science.ndim != 3 or error.shape != science.shape or quality.shape != science.shape:
        raise ValueError("JWST SCI/ERR/DQ must share shape [integrations,rows,columns]")
    if science.shape[0] < 1 or science.shape[1] < 1 or science.shape[2] < 8:
        raise ValueError("rateints cube is too small for spectral extraction")
    if int(do_not_use_bit) <= 0:
        raise ValueError("do_not_use_bit must be a positive integer bit mask")
    fraction = float(minimum_valid_fraction)
    if not np.isfinite(fraction) or not (0.0 < fraction <= 1.0):
        raise ValueError("minimum_valid_fraction must be in (0,1]")

    start, stop = _validate_aperture(aperture_rows, science.shape[1])
    aperture_height = stop - start
    ap_sci = science[:, start:stop, :]
    ap_err = error[:, start:stop, :]
    ap_dq = quality[:, start:stop, :]

    pixel_bad = (ap_dq.astype(np.uint64) & np.uint64(int(do_not_use_bit))) != 0
    pixel_bad |= ~np.isfinite(ap_sci)
    pixel_bad |= ~np.isfinite(ap_err) | (ap_err <= 0.0)
    pixel_good = ~pixel_bad

    required_valid = int(np.ceil(fraction * aperture_height))
    valid_count = np.sum(pixel_good, axis=1)
    band_bad = valid_count < required_valid

    safe_sci = np.where(pixel_good, ap_sci, 0.0)
    safe_var = np.where(pixel_good, ap_err * ap_err, 0.0)
    flux = np.sum(safe_sci, axis=1)
    variance = np.sum(safe_var, axis=1)

    positive_variance = variance[np.isfinite(variance) & (variance > 0.0)]
    if positive_variance.size == 0:
        raise ValueError("rateints aperture contains no finite positive uncertainty support")
    variance_fill = float(np.max(positive_variance))
    invalid_variance = ~np.isfinite(variance) | (variance <= 0.0)
    band_bad |= invalid_variance
    variance = variance.copy()
    variance[invalid_variance] = variance_fill

    invalid_flux = ~np.isfinite(flux)
    band_bad |= invalid_flux
    flux = flux.copy()
    flux[invalid_flux] = 0.0

    n_frames, n_bands = flux.shape
    if spectral_coordinate is None:
        coordinate = np.arange(n_bands, dtype=np.float64)
        coordinate_kind = "DETECTOR_PIXEL"
        coordinate_units = "pixel"
    else:
        coordinate = np.asarray(spectral_coordinate, dtype=np.float64)
        if coordinate.shape != (n_bands,) or not np.all(np.isfinite(coordinate)):
            raise ValueError("spectral_coordinate must be finite with one value per detector column")
        coordinate_kind = "PROVIDED_SPECTRAL_COORDINATE"
        coordinate_units = "caller_declared"

    ts = None if timestamps is None else np.asarray(timestamps, dtype=np.float64)
    if ts is not None and (ts.shape != (n_frames,) or not np.all(np.isfinite(ts))):
        raise ValueError("timestamps must contain one finite value per integration")

    prov = {} if provenance is None else dict(provenance)
    prov.update(
        {
            "schema": SCHEMA,
            "source_product": "JWST_RATEINTS",
            "array_convention": "INTEGRATION_Y_X",
            "aperture_rows": [int(start), int(stop)],
            "aperture_height": int(aperture_height),
            "minimum_valid_fraction": fraction,
            "required_valid_pixels_per_band": int(required_valid),
            "do_not_use_bit": int(do_not_use_bit),
            "coordinate_kind": coordinate_kind,
            "coordinate_units": coordinate_units,
            "extraction": "FIXED_APERTURE_SUM",
            "uncertainty_propagation": "SUM_PIXEL_VARIANCE",
            "masked_output_samples": int(np.sum(band_bad)),
            "detector": detector,
        }
    )

    return make_observational_contract(
        flux,
        coordinate,
        variance=variance,
        bad_pixel_mask=band_bad,
        timestamps=ts,
        instrument=instrument,
        axis_mode="PROVIDED",
        provenance=prov,
    )


def load_jwst_rateints_contract(
    path: str | Path,
    aperture_rows,
    *,
    spectral_coordinate=None,
    do_not_use_bit: int = DEFAULT_DO_NOT_USE_BIT,
    minimum_valid_fraction: float = 1.0,
) -> ObservationalSpectralContract:
    """Load a JWST rateints FITS product with an explicit fixed aperture."""
    try:
        from astropy.io import fits
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError("JWST rateints FITS loading requires optional astropy") from exc

    p = Path(path)
    with fits.open(p, memmap=True) as hdul:
        names = {str(hdu.header.get("EXTNAME", "")).strip().upper(): i for i, hdu in enumerate(hdul)}
        for required in ("SCI", "ERR", "DQ"):
            if required not in names:
                raise ValueError(f"JWST rateints product is missing {required} extension")

        primary = hdul[0].header
        telescope = str(primary.get("TELESCOP", "")).strip().upper()
        if telescope and telescope != "JWST":
            raise ValueError(f"expected JWST FITS product, found TELESCOP={telescope}")

        sci = np.asarray(hdul[names["SCI"]].data, dtype=np.float64)
        err = np.asarray(hdul[names["ERR"]].data, dtype=np.float64)
        dq = np.asarray(hdul[names["DQ"]].data)
        if sci.ndim != 3:
            raise ValueError("JWST rateints SCI extension must be a three-dimensional integration cube")

        int_times = hdul[names["INT_TIMES"]].data if "INT_TIMES" in names else None
        timestamps, timestamp_column = _timestamp_from_int_times(int_times, sci.shape[0])
        provenance = {
            "path": str(p),
            "telescope": telescope or "JWST",
            "instrument": str(primary.get("INSTRUME", "")),
            "detector": str(primary.get("DETECTOR", "")),
            "exp_type": str(primary.get("EXP_TYPE", "")),
            "cal_ver": str(primary.get("CAL_VER", "")),
            "product_type": "rateints",
            "timestamp_column": timestamp_column,
        }

    return extract_rateints_aperture(
        sci,
        err,
        dq,
        aperture_rows,
        spectral_coordinate=spectral_coordinate,
        timestamps=timestamps,
        instrument=provenance["instrument"] or "JWST",
        detector=provenance["detector"] or None,
        do_not_use_bit=int(do_not_use_bit),
        minimum_valid_fraction=float(minimum_valid_fraction),
        provenance=provenance,
    )


__all__ = [
    "SCHEMA",
    "DEFAULT_DO_NOT_USE_BIT",
    "extract_rateints_aperture",
    "load_jwst_rateints_contract",
]
