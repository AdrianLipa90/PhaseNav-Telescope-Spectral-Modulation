import numpy as np

from phasenav_telescope.observational_contract_v18 import make_observational_contract
from phasenav_telescope.observational_segment_merge_v22 import merge_observational_segments
from phasenav_telescope.real_background_injection_v20 import injection_recovery_trial


def test_v22_timestamp_merge_preserves_v20_differential_recovery():
    rng = np.random.default_rng(22020)
    n_frames, n_bands = 32, 160
    wave = np.linspace(0.8, 2.8, n_bands)
    time = 59000.0 + np.arange(n_frames, dtype=np.float64) / 86400.0
    spectral = 500.0 + 20.0 * np.sin(np.linspace(0.0, 7.0, n_bands))
    temporal = 1.0 + 0.005 * np.cos(np.linspace(0.0, 4.0, n_frames))
    flux = temporal[:, None] * spectral[None, :]
    flux += rng.normal(0.0, 0.2, size=flux.shape)
    variance = np.full_like(flux, 0.04)

    def segment(a, b, label):
        return make_observational_contract(
            flux[a:b],
            wave,
            variance=variance[a:b],
            bad_pixel_mask=np.zeros((b-a, n_bands), dtype=bool),
            timestamps=time[a:b],
            instrument="NIRISS",
            axis_mode="PROVIDED",
            provenance={"segment": label},
        )

    s1 = segment(0, 11, "seg001")
    s2 = segment(11, 21, "seg002")
    s3 = segment(21, 32, "seg003")
    merged = merge_observational_segments([s2, s3, s1])

    assert np.all(np.diff(merged.timestamps) > 0.0)
    assert np.allclose(merged.flux, flux, rtol=0.0, atol=0.0)
    assert merged.provenance["segment_count"] == 3
    assert merged.provenance["spectral_resampling_performed"] is False

    result = injection_recovery_trial(
        merged,
        [1.0, 0.06],
        modulation_depth=0.35,
        null_shift=7,
    )
    assert result["max_abs_recovery_error"] < 1e-10
    assert result["universally_good_channels"] == n_bands
