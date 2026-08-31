import numpy as np
import pytest

from phasenav_telescope.jwst_x1dints_v19 import jwst_x1dints_table_contract
from phasenav_telescope.spectral_permutation_v23 import restore_original_spectral_order


def _permuted_table(n_int=4, n_bands=16):
    dtype = [
        ("INT_NUM", "i4"),
        ("MID_TIME_MJD", "f8"),
        ("WAVELENGTH", "f8", (n_bands,)),
        ("FLUX", "f8", (n_bands,)),
        ("FLUX_ERROR", "f8", (n_bands,)),
        ("DQ", "u4", (n_bands,)),
    ]
    table = np.zeros(n_int, dtype=dtype)
    table["INT_NUM"] = np.arange(1, n_int + 1)
    table["MID_TIME_MJD"] = 60000.0 + np.arange(n_int) / 1000.0
    sorted_wave = np.linspace(1.0, 2.0, n_bands)
    permutation = np.r_[np.arange(0, n_bands, 2), np.arange(1, n_bands, 2)]
    input_wave = sorted_wave[permutation]
    table["WAVELENGTH"] = input_wave[None, :]
    base_flux = 100.0 * np.arange(n_int)[:, None] + np.arange(n_bands)[None, :]
    table["FLUX"] = base_flux[:, permutation]
    table["FLUX_ERROR"] = (0.02 + 0.001 * np.arange(n_bands)[permutation])[None, :]
    table["DQ"][1, permutation.tolist().index(7)] = 1
    return table, sorted_wave, base_flux


def test_v19_v23_sorts_nonmonotonic_jwst_grid_without_resampling():
    table, sorted_wave, base_flux = _permuted_table()
    c = jwst_x1dints_table_contract(table, instrument="NIRISS")
    assert np.array_equal(c.wavelength, sorted_wave)
    assert np.array_equal(c.flux, base_flux)
    receipt = c.provenance["spectral_permutation"]
    assert receipt["identity_permutation"] is False
    assert receipt["interpolation_performed"] is False
    assert receipt["resampling_performed"] is False
    assert c.bad_pixel_mask[1, 7]


def test_v19_v23_receipt_restores_exact_filtered_input_order():
    table, _, _ = _permuted_table()
    original_wave = table["WAVELENGTH"][0].copy()
    original_flux = table["FLUX"].copy()
    original_error = table["FLUX_ERROR"].copy()
    original_dq = table["DQ"].copy()
    c = jwst_x1dints_table_contract(table)
    receipt = c.provenance["spectral_permutation"]
    restored_wave, (restored_flux, restored_variance, restored_mask) = restore_original_spectral_order(
        c.wavelength,
        (c.flux, c.variance, c.bad_pixel_mask),
        receipt,
    )
    assert np.array_equal(restored_wave, original_wave)
    assert np.array_equal(restored_flux, original_flux)
    assert np.array_equal(restored_variance, original_error**2)
    assert np.array_equal(restored_mask, (original_dq & 1) != 0)


def test_v19_can_explicitly_refuse_sorting_and_fail_on_nonmonotonic_axis():
    table, _, _ = _permuted_table()
    with pytest.raises(ValueError, match="strictly monotonic"):
        jwst_x1dints_table_contract(table, sort_wavelength=False)
