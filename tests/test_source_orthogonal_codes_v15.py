import numpy as np

from phasenav_telescope.source_orthogonal_codes_v15 import (
    orthogonalize_source_codes,
    source_code_gram,
    unified_modulation_source_orthogonal_v15,
)


def test_v15_source_whitening_reduces_global_offdiagonal_gram():
    packet = unified_modulation_source_orthogonal_v15(2, 64, 256)
    gram = source_code_gram(packet["codes"])
    offdiag = gram - np.eye(2)
    assert np.max(np.abs(offdiag)) < 1e-4


def test_v15_restores_per_band_unit_rms():
    packet = unified_modulation_source_orthogonal_v15(2, 64, 256)
    rms = np.sqrt(np.mean(packet["codes"] * packet["codes"], axis=1))
    assert np.allclose(rms, 1.0, rtol=1e-12, atol=1e-12)


def test_v15_whitening_is_deterministic_and_observation_free():
    packet1 = unified_modulation_source_orthogonal_v15(2, 64, 256)
    packet2 = unified_modulation_source_orthogonal_v15(2, 64, 256)
    assert np.allclose(packet1["codes"], packet2["codes"], rtol=0.0, atol=0.0)
    assert packet1["observation_data_used_for_whitening"] is False
