import numpy as np

from phasenav_telescope.modulation import gaussian_phase_windows
from phasenav_telescope.spectral_coordinates_v12 import (
    gaussian_spectral_polar_factors,
    spectrum_from_stable_t36,
    spectrum_via_polar_gaussian_map,
    stable_t36_coordinates,
    stable_t36_from_spectrum,
)


def test_v12_polar_factorization_preserves_gaussian_map():
    W = gaussian_phase_windows(256)
    A, Q = gaussian_spectral_polar_factors(256)
    assert np.allclose(W, A @ Q, rtol=1e-12, atol=1e-12)
    assert np.allclose(Q @ Q.T, np.eye(36), rtol=1e-12, atol=1e-12)
    assert np.allclose(A, A.T, rtol=1e-12, atol=1e-12)
    assert np.linalg.eigvalsh(A)[0] > 0.0


def test_v12_forward_signal_is_unchanged():
    rng = np.random.default_rng(20260831)
    coefficients = rng.normal(size=(17, 36))
    direct = coefficients @ gaussian_phase_windows(256)
    via_polar = spectrum_via_polar_gaussian_map(coefficients, 256)
    assert np.allclose(direct, via_polar, rtol=1e-11, atol=1e-11)


def test_v12_stable_coordinate_analysis_roundtrip_on_row_space():
    rng = np.random.default_rng(31082026)
    coefficients = rng.normal(size=(11, 36))
    stable = stable_t36_coordinates(coefficients, 256)
    spectrum = spectrum_from_stable_t36(stable, 256)
    recovered = stable_t36_from_spectrum(spectrum, 256)
    assert np.allclose(recovered, stable, rtol=1e-12, atol=1e-12)
