import numpy as np

from phasenav_telescope.jwst_rateints_v21 import extract_rateints_aperture
from phasenav_telescope.real_background_injection_v20 import injection_recovery_trial


def test_v21_rateints_background_runs_through_v20_differential_receiver():
    rng = np.random.default_rng(21021)
    n_frames, n_rows, n_bands = 32, 5, 160
    spectral_shape = 800.0 + 40.0 * np.sin(np.linspace(0.0, 8.0, n_bands))
    temporal = 1.0 + 0.01 * np.sin(np.linspace(0.0, 5.0, n_frames))
    sci = temporal[:, None, None] * spectral_shape[None, None, :]
    sci = np.broadcast_to(sci, (n_frames, n_rows, n_bands)).copy()
    sci += rng.normal(0.0, 0.4, size=sci.shape)
    err = np.full_like(sci, 0.4)
    dq = np.zeros(sci.shape, dtype=np.uint32)

    contract = extract_rateints_aperture(
        sci,
        err,
        dq,
        (1, 4),
        timestamps=np.arange(n_frames, dtype=np.float64),
        instrument="NIRSPEC",
        detector="NRS1",
    )
    result = injection_recovery_trial(
        contract,
        [1.0, 0.06],
        modulation_depth=0.35,
        null_shift=7,
    )

    assert result["background_origin"] == "OBSERVATIONAL_CONTRACT"
    assert result["injected_signal_origin"] == "SYNTHETIC_PHASE_NAV_CODE"
    assert result["n_frames"] == n_frames
    assert result["n_bands"] == n_bands
    assert result["universally_good_channels"] == n_bands
    assert result["max_abs_recovery_error"] < 1e-10
    assert result["null_control"]["shift_frames"] == 7
    assert np.isfinite(result["null_control"]["norm"])
