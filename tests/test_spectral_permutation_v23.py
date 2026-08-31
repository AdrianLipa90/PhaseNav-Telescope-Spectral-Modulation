import numpy as np
import pytest

from phasenav_telescope.spectral_permutation_v23 import (
    lossless_sort_spectral_axis,
    restore_original_spectral_order,
)


def test_v23_applies_one_exact_permutation_and_roundtrips_all_arrays():
    wave = np.array([1.4, 1.0, 1.7, 1.2, 2.1, 1.9, 2.5, 2.3], dtype=np.float64)
    flux = np.arange(24, dtype=np.float64).reshape(3, 8)
    variance = 0.1 + flux / 100.0
    dq = np.arange(24, dtype=np.uint32).reshape(3, 8)

    sorted_wave, (sorted_flux, sorted_variance, sorted_dq), receipt = lossless_sort_spectral_axis(
        wave, flux, variance, dq
    )
    assert np.all(np.diff(sorted_wave) > 0.0)
    assert receipt["interpolation_performed"] is False
    assert receipt["resampling_performed"] is False
    assert receipt["sample_values_modified"] is False
    assert sorted_dq.dtype == dq.dtype

    restored_wave, (restored_flux, restored_variance, restored_dq) = restore_original_spectral_order(
        sorted_wave, (sorted_flux, sorted_variance, sorted_dq), receipt
    )
    assert np.array_equal(restored_wave, wave)
    assert np.array_equal(restored_flux, flux)
    assert np.array_equal(restored_variance, variance)
    assert np.array_equal(restored_dq, dq)


def test_v23_identity_input_records_identity_permutation():
    wave = np.linspace(1.0, 2.0, 16)
    flux = np.arange(32, dtype=np.float64).reshape(2, 16)
    sorted_wave, (sorted_flux,), receipt = lossless_sort_spectral_axis(wave, flux)
    assert receipt["identity_permutation"] is True
    assert np.array_equal(sorted_wave, wave)
    assert np.array_equal(sorted_flux, flux)


def test_v23_rejects_duplicate_wavelengths_and_shape_mismatch():
    wave = np.linspace(1.0, 2.0, 16)
    wave[7] = wave[6]
    with pytest.raises(ValueError, match="unique"):
        lossless_sort_spectral_axis(wave, np.ones((2, 16)))

    with pytest.raises(ValueError, match="final axis"):
        lossless_sort_spectral_axis(np.linspace(1.0, 2.0, 16), np.ones((2, 15)))


def test_v23_descending_sort_is_lossless_and_roundtrips():
    wave = np.array([1.4, 1.0, 1.7, 1.2, 2.1, 1.9, 2.5, 2.3], dtype=np.float64)
    flux = np.arange(16, dtype=np.float64).reshape(2, 8)
    sorted_wave, (sorted_flux,), receipt = lossless_sort_spectral_axis(
        wave, flux, ascending=False
    )
    assert np.all(np.diff(sorted_wave) < 0.0)
    restored_wave, (restored_flux,) = restore_original_spectral_order(
        sorted_wave, (sorted_flux,), receipt
    )
    assert np.array_equal(restored_wave, wave)
    assert np.array_equal(restored_flux, flux)
