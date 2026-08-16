"""V8-A detector-noise-aware complementary-pair statistic."""
from phasenav_telescope.noise_aware_pair_v8a import (
    SCHEMA,
    detector_noise_mixing_matrix,
    detector_noise_sigma,
    noise_aware_pair_defect,
    noise_aware_pair_ratio,
    noise_aware_stochastic_axis,
    noise_aware_packet,
)

__all__ = [
    "SCHEMA",
    "detector_noise_mixing_matrix",
    "detector_noise_sigma",
    "noise_aware_pair_defect",
    "noise_aware_pair_ratio",
    "noise_aware_stochastic_axis",
    "noise_aware_packet",
]
