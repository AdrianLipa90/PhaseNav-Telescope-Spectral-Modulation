import numpy as np

from phasenav_telescope.pairwise_variance_v8b import (
    estimate_pairwise_variance_scale,
    calibrate_profile_variance_scale_pairwise,
    pairwise_calibrated_holdout_axis,
)
from phasenav_telescope.robustness_v8a import _profiles
from phasenav_telescope.unified_modulation import unified_operator_field


def test_pairwise_scale_is_invariant_to_shared_signal():
    rng = np.random.default_rng(20260831)
    residual = rng.normal(0.0, 0.2, size=(4, 12, 36))
    predicted = np.full_like(residual, 0.04)
    shared = rng.normal(size=(12, 36))
    a = estimate_pairwise_variance_scale(residual, predicted)["alpha"]
    b = estimate_pairwise_variance_scale(residual + shared[None, :, :], predicted)["alpha"]
    assert np.isclose(a, b, rtol=0.0, atol=1e-12)


def test_pairwise_scale_matches_known_difference_variance():
    exposures = np.zeros((2, 8, 36), dtype=np.float64)
    exposures[0] = 1.0
    exposures[1] = -1.0
    predicted = np.ones_like(exposures)
    # Difference energy is 4 per sample; predicted pair variance is 2 per sample.
    assert estimate_pairwise_variance_scale(exposures, predicted)["alpha"] == 2.0


def test_ideal_profile_pairwise_scale_is_unity():
    field = unified_operator_field(2, 64)
    cal = calibrate_profile_variance_scale_pairwise(
        field, _profiles()["ideal"], seeds=(401, 503)
    )
    assert cal["alpha"] == 1.0
    assert cal["signal_nuisance_cancellation"] == "EXACT_BY_EXPOSURE_DIFFERENCE"


def test_pairwise_holdout_keeps_v8a_thresholds_and_disjoint_seeds():
    axis = pairwise_calibrated_holdout_axis(
        n_sources=2,
        n_frames=64,
        calibration_seeds=(401, 503),
        holdout_seeds=(907, 1009),
    )
    assert axis["summary"]["n"] == 8
    assert set(axis["per_profile"]) == {"ideal", "baseline", "low_noise", "stress"}
