from __future__ import annotations

from typing import Iterable

import numpy as np

from .observational_contract_v18 import (
    ObservationalSpectralContract,
    make_observational_contract,
)

SCHEMA = "PHASENAV_TELESCOPE_OBSERVATIONAL_SEGMENT_MERGE_V22"


def merge_observational_segments(
    segments: Iterable[ObservationalSpectralContract],
    *,
    require_timestamps: bool = True,
    wavelength_rtol: float = 0.0,
    wavelength_atol: float = 0.0,
) -> ObservationalSpectralContract:
    """Merge already-normalized observational segments without resampling.

    V22 is deliberately lossless with respect to spectral samples. Every
    segment must already use the same band count and an equal spectral grid
    under the explicitly supplied tolerance. Flux, variance and masks are
    concatenated only along time. When timestamps are required, the merged
    samples are stably ordered by timestamp and duplicate/non-increasing times
    are rejected.
    """
    items = list(segments)
    if not items:
        raise ValueError("at least one observational segment is required")
    if float(wavelength_rtol) < 0.0 or float(wavelength_atol) < 0.0:
        raise ValueError("wavelength tolerances must be non-negative")

    validated = [item.validate() for item in items]
    for item in validated:
        if np.asarray(item.flux).ndim != 2:
            raise ValueError("V22 merges only explicit [time,bands] segments; ensemble policy is separate")

    reference = validated[0]
    reference_wave = np.asarray(reference.wavelength, dtype=np.float64)
    reference_axis_mode = str(reference.axis_mode)
    n_bands = reference.n_bands

    instruments = {str(x.instrument) for x in validated if x.instrument not in (None, "")}
    if len(instruments) > 1:
        raise ValueError("observational segments declare incompatible instruments")
    instrument = next(iter(instruments)) if instruments else None

    variance_presence = [x.variance is not None for x in validated]
    if any(variance_presence) and not all(variance_presence):
        raise ValueError("all segments must either provide variance or all omit it")

    timestamp_presence = [x.timestamps is not None for x in validated]
    if require_timestamps and not all(timestamp_presence):
        raise ValueError("V22 requires timestamps for every segment by default")
    if any(timestamp_presence) and not all(timestamp_presence):
        raise ValueError("mixed timestamp availability is ambiguous")

    flux_parts = []
    variance_parts = []
    mask_parts = []
    timestamp_parts = []
    segment_receipts = []

    for index, item in enumerate(validated):
        flux_item = np.asarray(item.flux, dtype=np.float64)
        if item.n_bands != n_bands:
            raise ValueError("segment band counts disagree")
        if str(item.axis_mode) != reference_axis_mode:
            raise ValueError("segment spectral axis modes disagree")
        wave = np.asarray(item.wavelength, dtype=np.float64)
        if not np.allclose(
            wave,
            reference_wave,
            rtol=float(wavelength_rtol),
            atol=float(wavelength_atol),
        ):
            delta = np.abs(wave - reference_wave)
            scale = np.maximum(np.abs(reference_wave), np.finfo(np.float64).tiny)
            raise ValueError(
                "segment spectral grids differ; explicit resampling is required "
                f"(segment={index}, max_abs={float(np.max(delta))}, "
                f"max_rel={float(np.max(delta / scale))})"
            )

        flux_parts.append(flux_item)
        if item.variance is not None:
            variance_parts.append(np.asarray(item.variance, dtype=np.float64))
        if item.bad_pixel_mask is None:
            mask_parts.append(np.zeros(flux_item.shape, dtype=bool))
        else:
            mask_parts.append(np.asarray(item.bad_pixel_mask, dtype=bool))
        if item.timestamps is not None:
            timestamp_parts.append(np.asarray(item.timestamps, dtype=np.float64))

        segment_receipts.append(
            {
                "input_index": int(index),
                "n_frames": int(item.n_frames),
                "instrument": item.instrument,
                "axis_mode": item.axis_mode,
                "has_variance": bool(item.variance is not None),
                "has_mask": bool(item.bad_pixel_mask is not None),
                "has_timestamps": bool(item.timestamps is not None),
                "provenance": item.provenance,
            }
        )

    flux = np.concatenate(flux_parts, axis=0)
    variance = np.concatenate(variance_parts, axis=0) if variance_parts else None
    mask = np.concatenate(mask_parts, axis=0)

    if timestamp_parts:
        timestamps = np.concatenate(timestamp_parts, axis=0)
        order = np.argsort(timestamps, kind="stable")
        sorted_timestamps = timestamps[order]
        if np.any(np.diff(sorted_timestamps) <= 0.0):
            raise ValueError("segment timestamps must be globally unique and strictly increasing")
        flux = flux[order]
        mask = mask[order]
        if variance is not None:
            variance = variance[order]
        timestamps = sorted_timestamps
        ordering = "STRICT_TIMESTAMP_ASCENDING"
    else:
        timestamps = None
        ordering = "EXPLICIT_INPUT_SEGMENT_ORDER"

    provenance = {
        "schema": SCHEMA,
        "segment_count": int(len(validated)),
        "total_frames": int(flux.shape[0]),
        "n_bands": int(n_bands),
        "ordering": ordering,
        "require_timestamps": bool(require_timestamps),
        "spectral_resampling_performed": False,
        "wavelength_rtol": float(wavelength_rtol),
        "wavelength_atol": float(wavelength_atol),
        "segments": segment_receipts,
    }

    return make_observational_contract(
        flux,
        reference_wave,
        variance=variance,
        bad_pixel_mask=mask,
        timestamps=timestamps,
        instrument=instrument,
        axis_mode=reference_axis_mode,
        provenance=provenance,
    )


__all__ = ["SCHEMA", "merge_observational_segments"]
