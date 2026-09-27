import numpy as np

from phasenav_telescope.recursive_residual_input_v27 import (
    build_recursive_residual_input_v27,
)


def _case(runs=16, bands=256):
    x = np.linspace(-1.0, 1.0, bands)
    model = np.tile(1.0 - 0.2 * np.exp(-0.5 * (x / 0.15) ** 2), (runs, 1))
    jitter = 0.2 * np.sin(2 * np.pi * np.arange(runs) / 7.0)
    gain = 1.0 + 0.05 * np.cos(2 * np.pi * np.arange(runs) / 9.0)
    raw = (
        model
        + (gain[:, None] - 1.0) * model
        - jitter[:, None] * np.gradient(model, axis=1)
    )
    return raw, model, jitter, gain


def test_v27_builds_typed_run_permutation_nuisance_packet():
    raw, model, jitter, gain = _case()
    out = build_recursive_residual_input_v27(
        raw, model, jitter_px=jitter, gain=gain, source_prefix="SYNTH"
    )

    assert out["raw_runs"].shape == raw.shape
    assert set(out["nuisance_components"]) == {"gain_drift", "wavelength_jitter"}
    assert out["nuisance_metadata"]["gain_drift"]["null_policy"] == "run_permutation"
    assert out["nuisance_metadata"]["wavelength_jitter"]["null_policy"] == "run_permutation"
    assert out["receipt"]["gremlin_target_schema"] == "GREMLIN_RECURSIVE_RESIDUAL_DECOMPOSITION_V0_3"


def test_v27_uses_universally_good_channels_only():
    raw, model, jitter, gain = _case()
    mask = np.zeros(raw.shape, dtype=bool)
    mask[3, 10] = True
    mask[:, 20] = True
    out = build_recursive_residual_input_v27(
        raw,
        model,
        jitter_px=jitter,
        gain=gain,
        bad_pixel_mask=mask,
    )
    assert out["raw_runs"].shape[1] == raw.shape[1] - 2
    assert out["receipt"]["universally_good_channels"] == raw.shape[1] - 2


def test_v27_fails_closed_beyond_first_order_jitter_gate():
    raw, model, jitter, gain = _case()
    jitter = jitter.copy()
    jitter[0] = 0.8
    try:
        build_recursive_residual_input_v27(
            raw, model, jitter_px=jitter, gain=gain
        )
    except ValueError as exc:
        assert "linearization gate" in str(exc)
    else:
        raise AssertionError("large jitter did not fail closed")


def test_v27_rejects_nonpositive_gain():
    raw, model, jitter, gain = _case()
    gain = gain.copy()
    gain[2] = 0.0
    try:
        build_recursive_residual_input_v27(
            raw, model, jitter_px=jitter, gain=gain
        )
    except ValueError as exc:
        assert "gain" in str(exc)
    else:
        raise AssertionError("nonpositive gain accepted")


def test_v27_commitments_change_when_raw_changes():
    raw, model, jitter, gain = _case()
    a = build_recursive_residual_input_v27(
        raw, model, jitter_px=jitter, gain=gain
    )
    raw2 = raw.copy()
    raw2[0, 0] += 1e-6
    b = build_recursive_residual_input_v27(
        raw2, model, jitter_px=jitter, gain=gain
    )
    assert (
        a["receipt"]["commitments"]["raw_sha256"]
        != b["receipt"]["commitments"]["raw_sha256"]
    )
    assert a["receipt"]["packet_sha256"] != b["receipt"]["packet_sha256"]
