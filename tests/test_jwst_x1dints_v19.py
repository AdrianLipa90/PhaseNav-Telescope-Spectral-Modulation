import numpy as np
import pytest

from phasenav_telescope.jwst_x1dints_v19 import jwst_x1dints_table_contract


def _table(n_int=4, n_bands=16):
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
    wave = np.linspace(1.0, 2.0, n_bands)
    table["WAVELENGTH"] = wave[None, :]
    table["FLUX"] = 1.0 + 0.01 * np.arange(n_int)[:, None]
    table["FLUX_ERROR"] = 0.02
    return table


def test_v19_maps_current_row_per_integration_layout_to_v18_contract():
    table = _table()
    c = jwst_x1dints_table_contract(table, instrument="NIRSPEC")
    assert c.flux.shape == (4, 16)
    assert c.variance.shape == (4, 16)
    assert c.bad_pixel_mask.shape == (4, 16)
    assert c.timestamps.shape == (4,)
    assert c.axis_mode == "TABLE_COLUMN"
    assert c.instrument == "NIRSPEC"
    assert c.provenance["timestamp_mode"] == "MID_TIME_MJD"
    assert np.allclose(c.variance, 0.02**2)


def test_v19_dq_do_not_use_and_invalid_error_become_masked():
    table = _table()
    table["DQ"][1, 3] = 1
    table["FLUX_ERROR"][2, 7] = 0.0
    table["FLUX"][3, 9] = np.nan
    c = jwst_x1dints_table_contract(table)
    assert c.bad_pixel_mask[1, 3]
    assert c.bad_pixel_mask[2, 7]
    assert c.bad_pixel_mask[3, 9]
    assert np.all(np.isfinite(c.flux))
    assert np.all(np.isfinite(c.variance))
    assert np.all(c.variance > 0.0)


def test_v19_drops_channels_with_nonfinite_wavelength_in_any_integration():
    table = _table(n_bands=16)
    table["WAVELENGTH"][2, 4] = np.nan
    c = jwst_x1dints_table_contract(table)
    assert c.flux.shape == (4, 15)
    assert c.wavelength.shape == (15,)
    assert c.provenance["dropped_nonfinite_wavelength_channels"] == 1


def test_v19_fails_closed_when_integration_grids_need_resampling():
    table = _table()
    table["WAVELENGTH"][2] += 1e-3
    with pytest.raises(ValueError, match="explicit resampling is required"):
        jwst_x1dints_table_contract(table, wavelength_rtol=1e-10)


def test_v19_fails_closed_on_duplicate_integration_numbers():
    table = _table()
    table["INT_NUM"][2] = table["INT_NUM"][1]
    with pytest.raises(ValueError, match="must be unique"):
        jwst_x1dints_table_contract(table)


def test_v19_requires_current_tso_columns():
    table = _table()
    reduced = table[["INT_NUM", "MID_TIME_MJD", "WAVELENGTH", "FLUX", "FLUX_ERROR"]]
    with pytest.raises(ValueError, match="DQ"):
        jwst_x1dints_table_contract(reduced)
