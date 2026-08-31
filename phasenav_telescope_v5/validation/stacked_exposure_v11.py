"""Canonical V11 stacked-exposure covariance validation surface."""
from phasenav_telescope.stacked_exposure_v11 import (
    CALIBRATION_SEEDS_V11,
    HOLDOUT_SEEDS_V11,
    stacked_calibrated_noise_aware_pair_defect,
    stacked_exposure_holdout_axis,
    stacked_exposure_packet,
)

__all__ = [
    "CALIBRATION_SEEDS_V11",
    "HOLDOUT_SEEDS_V11",
    "stacked_calibrated_noise_aware_pair_defect",
    "stacked_exposure_holdout_axis",
    "stacked_exposure_packet",
]
