import numpy as np
import pytest

from phasenav_telescope.observational_contract_v18 import (
    linear_wavelength_axis,
    log10_wavelength_axis,
    make_observational_contract,
    variance_from_inverse_variance,
)


def test_v18_normalizes_single_spectrum_and_broadcasts_noise_metadata():
    flux = np.linspace(1.0, 2.0, 16)
    wavelength = np.linspace(500.0, 515.0, 16)
    variance = np.linspace(0.1, 0.2, 16)
    mask = np.zeros(16, dtype=bool)
    mask[3] = True
    c = make_observational_contract(
        flux,
        wavelength,
        variance=variance,
        bad_pixel_mask=mask,
        instrument="TEST",
    )
    assert c.flux.shape == (1, 16)
    assert c.variance.shape == (1, 16)
    assert c.bad_pixel_mask.shape == (1, 16)
    assert c.bad_pixel_mask[0, 3]
    assert c.noise_model_status == "KNOWN_OR_PROVIDED"


def test_v18_supports_per_band_metadata_for_time_series():
    flux = np.ones((5, 16), dtype=float)
    wavelength = np.linspace(600.0, 615.0, 16)
    c = make_observational_contract(
        flux,
        wavelength,
        variance=np.full(16, 0.25),
        bad_pixel_mask=np.arange(16) == 7,
        timestamps=np.arange(5, dtype=float),
    )
    assert c.variance.shape == flux.shape
    assert c.bad_pixel_mask.shape == flux.shape
    assert np.all(c.bad_pixel_mask[:, 7])
    assert c.timestamps.shape == (5,)


def test_v18_linear_and_log10_axes_are_explicit_and_monotonic():
    linear = linear_wavelength_axis(8, crval=4000.0, cdelt=2.0, crpix=1.0)
    log10 = log10_wavelength_axis(8, coeff0=3.5, coeff1=1e-4)
    assert np.all(np.diff(linear) > 0.0)
    assert np.all(np.diff(log10) > 0.0)
    assert linear[0] == 4000.0
    assert np.isclose(log10[0], 10.0**3.5)


def test_v18_inverse_variance_masks_invalid_samples():
    ivar = np.array([4.0, 1.0, 0.0, -2.0, np.nan, 9.0, 16.0, 25.0])
    variance, bad = variance_from_inverse_variance(ivar)
    assert np.isclose(variance[0], 0.25)
    assert np.isclose(variance[1], 1.0)
    assert np.isclose(variance[5], 1.0 / 9.0)
    assert np.array_equal(bad, np.array([False, False, True, True, True, False, False, False]))
    assert np.all(np.isfinite(variance))
    assert np.all(variance > 0.0)


def test_v18_fails_closed_on_nonmonotonic_wavelength():
    wavelength = np.linspace(1.0, 16.0, 16)
    wavelength[8] = wavelength[7]
    with pytest.raises(ValueError, match="strictly monotonic"):
        make_observational_contract(np.ones((2, 16)), wavelength)


def test_v18_fails_closed_on_incompatible_mask_shape():
    with pytest.raises(ValueError, match="broadcast-compatible"):
        make_observational_contract(
            np.ones((3, 16)),
            np.linspace(1.0, 16.0, 16),
            bad_pixel_mask=np.zeros((2, 16), dtype=bool),
        )
