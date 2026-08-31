import numpy as np
import pytest

from phasenav_telescope.jwst_rateints_v21 import extract_rateints_aperture


def _cube(n_frames=4, n_rows=6, n_bands=160):
    band = np.arange(n_bands, dtype=np.float64)[None, None, :]
    frame = np.arange(n_frames, dtype=np.float64)[:, None, None]
    row = np.arange(n_rows, dtype=np.float64)[None, :, None]
    sci = 100.0 * frame + 10.0 * row + band
    err = np.full_like(sci, 2.0)
    dq = np.zeros(sci.shape, dtype=np.uint32)
    return sci, err, dq


def test_v21_fixed_aperture_sum_and_variance_are_exact():
    sci, err, dq = _cube()
    contract = extract_rateints_aperture(
        sci,
        err,
        dq,
        (1, 4),
        timestamps=np.arange(4, dtype=np.float64),
        instrument="NIRSPEC",
        detector="NRS1",
    )
    expected_flux = np.sum(sci[:, 1:4, :], axis=1)
    expected_variance = np.sum(err[:, 1:4, :] ** 2, axis=1)
    assert contract.flux.shape == (4, 160)
    assert np.allclose(contract.flux, expected_flux, rtol=0.0, atol=0.0)
    assert np.allclose(contract.variance, expected_variance, rtol=0.0, atol=0.0)
    assert not np.any(contract.bad_pixel_mask)
    assert np.array_equal(contract.wavelength, np.arange(160, dtype=np.float64))
    assert contract.provenance["coordinate_kind"] == "DETECTOR_PIXEL"
    assert contract.provenance["extraction"] == "FIXED_APERTURE_SUM"


def test_v21_do_not_use_pixel_masks_output_band_at_fail_closed_default():
    sci, err, dq = _cube()
    dq[2, 2, 5] = 1
    contract = extract_rateints_aperture(sci, err, dq, (1, 4))
    assert contract.bad_pixel_mask[2, 5]
    assert int(np.sum(contract.bad_pixel_mask)) == 1
    assert np.all(np.isfinite(contract.flux))
    assert np.all(np.isfinite(contract.variance))
    assert np.all(contract.variance > 0.0)


def test_v21_explicit_partial_aperture_policy_can_admit_one_bad_pixel():
    sci, err, dq = _cube()
    dq[2, 2, 5] = 1
    contract = extract_rateints_aperture(
        sci,
        err,
        dq,
        (1, 4),
        minimum_valid_fraction=2.0 / 3.0,
    )
    assert not contract.bad_pixel_mask[2, 5]
    expected = sci[2, 1, 5] + sci[2, 3, 5]
    assert contract.flux[2, 5] == expected
    assert contract.variance[2, 5] == 8.0


def test_v21_invalid_error_is_masked_and_kept_finite():
    sci, err, dq = _cube()
    err[1, 1:4, 9] = 0.0
    contract = extract_rateints_aperture(sci, err, dq, (1, 4))
    assert contract.bad_pixel_mask[1, 9]
    assert np.isfinite(contract.variance[1, 9])
    assert contract.variance[1, 9] > 0.0


def test_v21_external_spectral_coordinate_is_preserved():
    sci, err, dq = _cube()
    wave = np.linspace(2.9, 5.2, sci.shape[-1])
    contract = extract_rateints_aperture(
        sci,
        err,
        dq,
        (0, 2),
        spectral_coordinate=wave,
    )
    assert np.allclose(contract.wavelength, wave, rtol=0.0, atol=0.0)
    assert contract.provenance["coordinate_kind"] == "PROVIDED_SPECTRAL_COORDINATE"


def test_v21_rejects_shape_and_aperture_ambiguity():
    sci, err, dq = _cube()
    with pytest.raises(ValueError):
        extract_rateints_aperture(sci[:, :, :-1], err, dq, (1, 4))
    with pytest.raises(ValueError):
        extract_rateints_aperture(sci, err, dq, (4, 4))
    with pytest.raises(ValueError):
        extract_rateints_aperture(sci, err, dq, (1, 4), minimum_valid_fraction=0.0)
