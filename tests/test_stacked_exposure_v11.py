import numpy as np

from phasenav_telescope.conjugate_zeta_v9 import conjugation_covariance_residual
from phasenav_telescope.half_duality_v8a import interleaved_pairs
from phasenav_telescope.instrument import SpectrographProfile
from phasenav_telescope.stacked_exposure_v11 import (
    CALIBRATION_SEEDS_V11,
    COVARIANCE_RESIDUAL_MAX,
    HOLDOUT_SEEDS_V11,
    covariance_probe_points,
    stacked_calibrated_noise_aware_pair_defect,
)


def test_v11_seed_sets_are_frozen_and_disjoint():
    assert CALIBRATION_SEEDS_V11 == (3407, 3503, 3607, 3701, 3803)
    assert HOLDOUT_SEEDS_V11 == (3907, 4001, 4103, 4201, 4303, 4409, 4507, 4603, 4703, 4801, 4903, 5003, 5101, 5209, 5303)
    assert set(CALIBRATION_SEEDS_V11).isdisjoint(HOLDOUT_SEEDS_V11)


def test_v11_stacked_statistic_is_exposure_order_invariant():
    rng = np.random.default_rng(20260831)
    exposures = 0.8 + 0.05 * rng.normal(size=(4, 32, 36))
    profile = SpectrographProfile(
        lsf_sigma_px=0.0,
        temporal_memory=0.0,
        wavelength_jitter_sigma_px=0.0,
        gain_drift_fraction=0.0,
        bad_pixel_fraction=0.0,
        read_noise_sigma=0.02,
        shot_noise_scale=0.0,
        correlated_noise=0.2,
    )
    masks = np.zeros((4, 36), dtype=bool)
    a = stacked_calibrated_noise_aware_pair_defect(
        exposures, profile, 1.0, interleaved_pairs(), bad_masks=masks
    )
    order = np.array([2, 0, 3, 1])
    b = stacked_calibrated_noise_aware_pair_defect(
        exposures[order], profile, 1.0, interleaved_pairs(), bad_masks=masks[order]
    )
    assert np.isclose(a, b, rtol=0.0, atol=1e-14)


def test_v11_keeps_v9_conjugation_covariance_gate():
    assert conjugation_covariance_residual(covariance_probe_points()) <= COVARIANCE_RESIDUAL_MAX
