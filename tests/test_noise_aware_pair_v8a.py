import numpy as np

from phasenav_telescope.half_duality_v8a import interleaved_pairs
from phasenav_telescope.instrument import SpectrographProfile, simulate_instrument
from phasenav_telescope.noise_aware_pair_v8a import (
    detector_noise_mixing_matrix, detector_noise_sigma, noise_aware_pair_defect,
    noise_aware_pair_ratio, noise_aware_stochastic_axis, noise_aware_packet,
)
from phasenav_telescope.unified_modulation import unified_operator_field


def test_noise_mixing_matrix_matches_channel_contract():
    W = detector_noise_mixing_matrix(SpectrographProfile(correlated_noise=0.25))
    assert W.shape == (36, 36)
    assert np.all(np.isfinite(W))


def test_noise_sigma_is_positive_and_finite():
    field = np.abs(unified_operator_field(1, 64)[0])
    sigma = detector_noise_sigma(field, SpectrographProfile())
    assert sigma.shape == field.shape
    assert np.all(np.isfinite(sigma)) and np.all(sigma > 0)


def test_ideal_profile_reduces_to_finite_pair_energy():
    field = np.abs(unified_operator_field(1, 64)[0])
    ideal = SpectrographProfile(lsf_sigma_px=0.0, temporal_memory=0.0, wavelength_jitter_sigma_px=0.0, gain_drift_fraction=0.0, bad_pixel_fraction=0.0, read_noise_sigma=0.0, shot_noise_scale=0.0, correlated_noise=0.0)
    d = noise_aware_pair_defect(field, ideal, interleaved_pairs())
    assert np.isfinite(d) and d > 0


def test_noise_aware_ratio_uses_declared_bad_pixel_mask():
    field = np.abs(unified_operator_field(1, 64)[0])
    profile = SpectrographProfile(bad_pixel_fraction=0.02)
    observed, meta = simulate_instrument(field, seed=7, profile=profile)
    r = noise_aware_pair_ratio(observed, profile, bad_pixel_mask=meta["bad_pixel_mask"])
    assert np.isfinite(r["ratio"]) and r["ratio"] > 0


def test_noise_aware_axis_is_blind_and_uses_frozen_profiles():
    a = noise_aware_stochastic_axis(n_sources=2, n_frames=64, seeds=(7, 31))
    assert set(a["per_profile"]) == {"ideal", "baseline", "low_noise", "stress"}
    assert a["per_profile"]["ideal"]["pass"]


def test_noise_aware_packet_remains_fail_closed_at_frozen_gate():
    p = noise_aware_packet()
    assert p["v7_shift_labels_used"] is False
    assert p["promotion_status"] == "CANDIDATE_NOT_PROMOTED"
    assert p["shift_reveal_gate"] == "NOT_OPEN"
    assert p["status"] == "NOISE_AWARE_PARTIAL_RECOVERY_FAIL_CLOSED"
    assert p["axis"]["summary"]["win_fraction"] < p["frozen_criteria"]["win_fraction_min"]
    assert p["axis"]["summary"]["median_ratio"] < p["frozen_criteria"]["median_ratio_max_exclusive"]
