import numpy as np

from phasenav_telescope.multi_exposure_holdout_v8a import (
    CALIBRATION_SEEDS, HOLDOUT_SEEDS, calibrate_profile_variance_scale,
    multi_exposure_holdout_axis, multi_exposure_holdout_packet,
)
from phasenav_telescope.robustness_v8a import _profiles
from phasenav_telescope.unified_modulation import unified_operator_field


def test_calibration_and_holdout_seeds_are_disjoint():
    assert set(CALIBRATION_SEEDS).isdisjoint(HOLDOUT_SEEDS)


def test_profile_variance_scale_is_positive():
    field = unified_operator_field(2, 64)
    cal = calibrate_profile_variance_scale(field, _profiles()["baseline"], seeds=CALIBRATION_SEEDS[:2])
    assert np.isfinite(cal["alpha"]) and cal["alpha"] > 0.0


def test_holdout_axis_preserves_source_profile_aggregation():
    axis = multi_exposure_holdout_axis(
        n_sources=2, n_frames=64,
        calibration_seeds=CALIBRATION_SEEDS[:2],
        holdout_seeds=HOLDOUT_SEEDS[:2],
    )
    assert axis["summary"]["n"] == 8
    assert set(axis["per_profile"]) == {"ideal", "baseline", "low_noise", "stress"}


def test_preregistered_full_holdout_is_fail_closed():
    packet = multi_exposure_holdout_packet()
    assert packet["status"] == "MULTI_EXPOSURE_HOLDOUT_FAIL_CLOSED"
    assert packet["shift_reveal_gate"] == "NOT_OPEN"
    assert packet["promotion_status"] == "CANDIDATE_NOT_PROMOTED"
    assert packet["v7_shift_labels_used"] is False


def test_preregistered_holdout_keeps_frozen_thresholds():
    packet = multi_exposure_holdout_packet()
    assert packet["frozen_criteria"] == {"win_fraction_min": 0.8, "median_ratio_max_exclusive": 1.0}
    assert packet["axis"]["summary"]["win_fraction"] == 0.65625
    assert packet["axis"]["summary"]["pass"] is False


def test_ideal_profile_remains_positive_control():
    packet = multi_exposure_holdout_packet()
    assert packet["axis"]["per_profile"]["ideal"]["pass"] is True
