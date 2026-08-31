import numpy as np

from phasenav_telescope.modulation_factorization_v13 import (
    reconstruct_projected_operator,
    unified_modulation_factorization_v13,
)
from phasenav_telescope.unified_modulation import unified_modulation_codes


def test_v13_preserves_existing_transmitted_codes_exactly():
    legacy_codes, legacy_phases, legacy_field = unified_modulation_codes(2, 64, 256)
    packet = unified_modulation_factorization_v13(2, 64, 256)
    assert np.allclose(packet["codes"], legacy_codes, rtol=0.0, atol=0.0)
    assert np.allclose(packet["phases"], legacy_phases, rtol=0.0, atol=0.0)
    assert np.allclose(packet["field"], legacy_field, rtol=0.0, atol=0.0)


def test_v13_reconstructs_prewhitened_projected_operator():
    packet = unified_modulation_factorization_v13(2, 64, 256)
    reconstructed = reconstruct_projected_operator(
        packet["spectral_mean"], packet["spectral_rms"], packet["codes"]
    )
    assert np.allclose(reconstructed, packet["raw_projected_operator"], rtol=1e-14, atol=1e-14)


def test_v13_codes_remain_per_band_unit_rms():
    packet = unified_modulation_factorization_v13(2, 64, 256)
    rms = np.sqrt(np.mean(packet["codes"] * packet["codes"], axis=1))
    assert np.allclose(rms, 1.0, rtol=1e-13, atol=1e-13)
