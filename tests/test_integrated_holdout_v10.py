from phasenav_telescope.integrated_holdout_v10 import (
    CALIBRATION_SEEDS_V10,
    HOLDOUT_SEEDS_V10,
    COVARIANCE_RESIDUAL_MAX,
    covariance_probe_points,
)
from phasenav_telescope.conjugate_zeta_v9 import conjugation_covariance_residual


def test_v10_seed_sets_are_frozen_and_disjoint():
    assert CALIBRATION_SEEDS_V10 == (2411, 2503, 2609, 2707, 2801)
    assert HOLDOUT_SEEDS_V10 == (2903, 3001, 3109, 3203, 3301)
    assert set(CALIBRATION_SEEDS_V10).isdisjoint(HOLDOUT_SEEDS_V10)


def test_v10_keeps_v9_conjugation_covariance_gate():
    assert conjugation_covariance_residual(covariance_probe_points()) <= COVARIANCE_RESIDUAL_MAX
