import numpy as np
import pytest

from phasenav_telescope.observational_contract_v18 import make_observational_contract
from phasenav_telescope.real_background_injection_v20 import injection_recovery_trial


def _contract(seed=20260831, n_frames=64, n_bands=256, mask=None):
    rng = np.random.default_rng(seed)
    x = np.linspace(-1.0, 1.0, n_bands)
    continuum = (
        rng.normal(0.0, 0.3, size=(n_frames, 1))
        + rng.normal(0.0, 0.12, size=(n_frames, 1)) * x[None, :]
        + rng.normal(0.0, 0.05, size=(n_frames, 1)) * x[None, :] ** 2
    )
    structured = 0.04 * np.sin(2.0 * np.pi * np.arange(n_frames)[:, None] / 11.0 + 4.0 * x[None, :])
    white = rng.normal(0.0, 0.02, size=(n_frames, n_bands))
    background = continuum + structured + white
    wavelength = np.linspace(2.8, 5.1, n_bands)
    return make_observational_contract(
        background,
        wavelength,
        bad_pixel_mask=mask,
        timestamps=np.arange(n_frames, dtype=float),
        instrument="REAL_BACKGROUND_TEST",
        provenance={"origin": "test_arbitrary_background"},
    )


def test_v20_differential_recovery_cancels_arbitrary_background():
    result = injection_recovery_trial(_contract(), [0.08, 0.03])
    assert result["background_origin"] == "OBSERVATIONAL_CONTRACT"
    assert result["injected_signal_origin"] == "SYNTHETIC_PHASE_NAV_CODE"
    assert result["max_abs_recovery_error"] < 1e-10
    assert result["recovery_rmse"] < 1e-10
    assert result["variance_oracle_used"] is False
    assert result["hidden_simulator_metadata_used"] is False
    assert np.all(np.isfinite(result["differential_estimate"]))
    assert result["control_source_condition"] < 1e10
    assert result["injected_source_condition"] < 1e10


def test_v20_respects_conservative_bad_channel_mask():
    mask = np.zeros((64, 256), dtype=bool)
    mask[4, 10] = True
    mask[:, 20] = True
    mask[30, 30] = True
    result = injection_recovery_trial(_contract(mask=mask), [0.08, 0.03])
    assert result["universally_good_channels"] == 253
    assert result["max_abs_recovery_error"] < 1e-10


def test_v20_null_shift_must_be_nonzero_modulo_frames():
    with pytest.raises(ValueError, match="non-zero"):
        injection_recovery_trial(_contract(), [0.08, 0.03], null_shift=64)


def test_v20_shifted_null_is_reported_separately():
    result = injection_recovery_trial(_contract(), [0.08, 0.03], null_shift=7)
    null = result["null_control"]
    assert null["shift_frames"] == 7
    assert np.isfinite(null["norm"])
    assert np.isfinite(null["true_code_norm"])
    assert null["true_code_norm"] > 0.0


def test_v20_refuses_implicit_observational_ensemble_collapse():
    contract = make_observational_contract(
        np.ones((2, 64, 256), dtype=float),
        np.linspace(2.8, 5.1, 256),
    )
    with pytest.raises(ValueError, match="requires one"):
        injection_recovery_trial(contract, [0.08, 0.03])
