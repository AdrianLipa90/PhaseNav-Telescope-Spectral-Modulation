import numpy as np
from phasenav_telescope.robustness_v8a import (
    WIN_FRACTION_THRESHOLD, pair_ratio, summarize, frame_count_axis,
    deterministic_instrument_axis, stochastic_instrument_axis,
    stochastic_ablation_axis, robustness_packet,
)
from phasenav_telescope.unified_modulation import unified_operator_field


def test_pair_ratio_is_finite():
    f=unified_operator_field(1,64)[0]
    r=pair_ratio(f)
    assert np.isfinite(r["ratio"]) and r["ratio"]>0

def test_summary_uses_frozen_criteria():
    s=summarize([{"ratio":0.8},{"ratio":0.9},{"ratio":1.1},{"ratio":0.7},{"ratio":0.6}])
    assert s["win_fraction"] == WIN_FRACTION_THRESHOLD
    assert s["pass"]

def test_frame_count_axis_passes_without_shift_labels():
    a=frame_count_axis(frame_counts=(64,128),n_sources=2)
    assert a["summary"]["pass"]

def test_deterministic_instrument_axis_passes_small_grid():
    a=deterministic_instrument_axis(n_sources=2,n_frames=64)
    assert a["summary"]["pass"]

def test_stochastic_axis_is_explicitly_profiled():
    a=stochastic_instrument_axis(n_sources=2,n_frames=64,seeds=(7,31))
    assert set(a["per_profile"]) == {"ideal","baseline","low_noise","stress"}
    assert a["per_profile"]["ideal"]["pass"]

def test_stochastic_ablation_localizes_model_noise_limit():
    a=stochastic_ablation_axis(n_sources=2,n_frames=64,seeds=(7,31))
    assert a["per_profile"]["jitter_only"]["pass"]
    assert a["per_profile"]["gain_only"]["pass"]
    assert a["per_profile"]["noise_uncorrelated"]["pass"] is False
    assert a["classification"] == "MODEL_NOISE_LIMITED"

def test_full_packet_is_fail_closed_and_blind_to_v7_shifts():
    p=robustness_packet()
    assert p["v7_shift_labels_used"] is False
    assert p["promotion_status"] == "CANDIDATE_NOT_PROMOTED"
    assert p["axes"]["frame_count"]["summary"]["pass"]
    assert p["axes"]["operator_perturbation"]["summary"]["pass"]
    assert p["axes"]["deterministic_instrument_resolution"]["summary"]["pass"]
    assert p["axes"]["stochastic_instrument"]["summary"]["pass"] is False
    assert p["status"] == "ROBUSTNESS_PARTIAL_PASS_NOISE_LIMITED"
    assert p["axes"]["stochastic_ablation"]["classification"] == "MODEL_NOISE_LIMITED"
