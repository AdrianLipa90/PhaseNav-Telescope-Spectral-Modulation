"""Prospective V8-A multi-exposure holdout with disjoint detector-noise calibration."""
from phasenav_telescope.multi_exposure_holdout_v8a import (
    SCHEMA, CALIBRATION_SEEDS, HOLDOUT_SEEDS, calibrate_profile_variance_scale,
    calibrated_noise_aware_pair_defect, multi_exposure_holdout_axis,
    multi_exposure_holdout_packet,
)

__all__ = [
    "SCHEMA", "CALIBRATION_SEEDS", "HOLDOUT_SEEDS",
    "calibrate_profile_variance_scale", "calibrated_noise_aware_pair_defect",
    "multi_exposure_holdout_axis", "multi_exposure_holdout_packet",
]
