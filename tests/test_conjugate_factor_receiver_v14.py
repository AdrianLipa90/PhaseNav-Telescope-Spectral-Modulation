import numpy as np

from phasenav_telescope.conjugate_factor_receiver_v14 import (
    unified_modulation_factorization_conjugate_v14,
    v14_structural_receipt,
)
from phasenav_telescope.modulation_factorization_v13 import reconstruct_projected_operator


def test_v14_factorization_reconstructs_projected_operator():
    packet = unified_modulation_factorization_conjugate_v14(2, 64, 256)
    reconstructed = reconstruct_projected_operator(
        packet["spectral_mean"], packet["spectral_rms"], packet["codes"]
    )
    assert np.allclose(reconstructed, packet["raw_projected_operator"], rtol=1e-14, atol=1e-14)


def test_v14_codes_are_per_band_unit_rms():
    packet = unified_modulation_factorization_conjugate_v14(2, 64, 256)
    rms = np.sqrt(np.mean(packet["codes"] * packet["codes"], axis=1))
    assert np.allclose(rms, 1.0, rtol=1e-13, atol=1e-13)


def test_v14_structural_receipt_is_finite_and_candidate_only():
    receipt = v14_structural_receipt(2, 64, 256)
    assert receipt["factor_reconstruction_relative_residual"] < 1e-12
    assert np.isfinite(receipt["code_max_abs_cross_correlation"])
    assert receipt["promotion_status"] == "CANDIDATE_ONLY"
