import numpy as np
import pytest

from phasenav_telescope.observational_contract_v18 import make_observational_contract
from phasenav_telescope.observational_segment_merge_v22 import merge_observational_segments


def _segment(times, offset=0.0, *, wave=None, instrument="NIRISS", variance=True, mask_index=None):
    times = np.asarray(times, dtype=np.float64)
    if wave is None:
        wave = np.linspace(0.8, 2.8, 160)
    wave = np.asarray(wave, dtype=np.float64)
    flux = offset + times[:, None] + 0.001 * np.arange(wave.size)[None, :]
    var = np.full_like(flux, 0.04) if variance else None
    mask = np.zeros_like(flux, dtype=bool)
    if mask_index is not None:
        mask[mask_index] = True
    return make_observational_contract(
        flux,
        wave,
        variance=var,
        bad_pixel_mask=mask,
        timestamps=times,
        instrument=instrument,
        axis_mode="PROVIDED",
        provenance={"segment_offset": float(offset)},
    )


def test_v22_merges_out_of_order_segments_by_timestamp_only():
    s1 = _segment([10.0, 11.0, 12.0], offset=100.0)
    s2 = _segment([1.0, 2.0], offset=200.0)
    s3 = _segment([20.0, 21.0], offset=300.0)
    merged = merge_observational_segments([s1, s3, s2])
    assert np.array_equal(merged.timestamps, [1.0, 2.0, 10.0, 11.0, 12.0, 20.0, 21.0])
    assert merged.flux.shape == (7, 160)
    assert merged.variance.shape == (7, 160)
    assert merged.bad_pixel_mask.shape == (7, 160)
    assert merged.provenance["ordering"] == "STRICT_TIMESTAMP_ASCENDING"
    assert merged.provenance["spectral_resampling_performed"] is False


def test_v22_preserves_variance_and_masks_through_timestamp_sort():
    s_late = _segment([5.0], offset=10.0, mask_index=(0, 7))
    s_early = _segment([1.0], offset=20.0, mask_index=(0, 9))
    merged = merge_observational_segments([s_late, s_early])
    assert merged.bad_pixel_mask[0, 9]
    assert merged.bad_pixel_mask[1, 7]
    assert np.allclose(merged.variance, 0.04, rtol=0.0, atol=0.0)


def test_v22_rejects_any_spectral_grid_change_by_default():
    wave = np.linspace(0.8, 2.8, 160)
    changed = wave.copy()
    changed[50] += 1e-12
    with pytest.raises(ValueError, match="resampling"):
        merge_observational_segments([
            _segment([1.0], wave=wave),
            _segment([2.0], wave=changed),
        ])


def test_v22_rejects_mixed_variance_availability():
    with pytest.raises(ValueError, match="variance"):
        merge_observational_segments([
            _segment([1.0], variance=True),
            _segment([2.0], variance=False),
        ])


def test_v22_rejects_duplicate_or_missing_timestamps_by_default():
    with pytest.raises(ValueError, match="globally unique"):
        merge_observational_segments([_segment([1.0]), _segment([1.0])])

    wave = np.linspace(0.8, 2.8, 160)
    no_time = make_observational_contract(
        np.ones((2, 160)), wave, timestamps=None, axis_mode="PROVIDED"
    )
    with pytest.raises(ValueError, match="requires timestamps"):
        merge_observational_segments([no_time])


def test_v22_explicit_no_timestamp_mode_preserves_input_order():
    wave = np.linspace(0.8, 2.8, 160)
    a = make_observational_contract(
        np.full((2, 160), 3.0), wave, timestamps=None, axis_mode="PROVIDED"
    )
    b = make_observational_contract(
        np.full((1, 160), 7.0), wave, timestamps=None, axis_mode="PROVIDED"
    )
    merged = merge_observational_segments([a, b], require_timestamps=False)
    assert merged.timestamps is None
    assert np.all(merged.flux[:2] == 3.0)
    assert np.all(merged.flux[2:] == 7.0)
    assert merged.provenance["ordering"] == "EXPLICIT_INPUT_SEGMENT_ORDER"


def test_v22_rejects_instrument_mismatch():
    with pytest.raises(ValueError, match="incompatible instruments"):
        merge_observational_segments([
            _segment([1.0], instrument="NIRISS"),
            _segment([2.0], instrument="NIRSPEC"),
        ])
