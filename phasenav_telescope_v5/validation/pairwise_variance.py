"""Pairwise repeated-exposure variance calibration for Telescope V8B."""

from phasenav_telescope.pairwise_variance_v8b import (
    SCHEMA,
    pairwise_variance_energy,
    estimate_pairwise_variance_scale,
    calibrate_profile_variance_scale_pairwise,
    pairwise_calibrated_holdout_axis,
    pairwise_calibration_packet,
)

__all__ = [
    "SCHEMA",
    "pairwise_variance_energy",
    "estimate_pairwise_variance_scale",
    "calibrate_profile_variance_scale_pairwise",
    "pairwise_calibrated_holdout_axis",
    "pairwise_calibration_packet",
]
