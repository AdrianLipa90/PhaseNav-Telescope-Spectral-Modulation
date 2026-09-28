import numpy as np

from phasenav_telescope.instrument import shift_rows_fractional
from phasenav_telescope.recursive_residual_input_v27 import build_recursive_residual_input_v27
from phasenav_telescope.recursive_residual_input_v28 import build_recursive_residual_input_v28


def _case(runs=16,bands=256,jitter_amp=0.42):
    x=np.arange(bands,dtype=float)
    base=(
        1.0
        -0.30*np.exp(-0.5*((x-110.0)/3.0)**2)
        -0.12*np.exp(-0.5*((x-150.0)/8.0)**2)
    )
    model=np.tile(base,(runs,1))
    jitter=jitter_amp*np.sin(2*np.pi*np.arange(runs)/7.0+0.2)
    gain=1.0+0.05*np.cos(2*np.pi*np.arange(runs)/9.0)
    shifted=shift_rows_fractional(model,jitter)
    raw=shifted*gain[:,None]
    return raw,model,jitter,gain


def test_v28_noiseless_instrument_closes_to_numeric_zero():
    raw,model,jitter,gain=_case()
    out=build_recursive_residual_input_v28(
        raw,model,jitter_px=jitter,gain=gain,source_prefix="SYNTH"
    )
    recon=out["initial_model_runs"].copy()
    for component in out["nuisance_components"].values():
        recon+=component
    assert np.linalg.norm(out["raw_runs"]-recon)<1e-12
    assert out["receipt"]["noiseless_forward_closure_residual"]<1e-12


def test_v27_first_order_jitter_leaves_deterministic_remainder_that_v28_removes():
    raw,model,jitter,gain=_case(jitter_amp=0.42)

    v27=build_recursive_residual_input_v27(
        raw,model,jitter_px=jitter,gain=gain,source_prefix="SYNTH"
    )
    recon27=v27["initial_model_runs"].copy()
    for component in v27["nuisance_components"].values():
        recon27+=component
    err27=float(np.linalg.norm(v27["raw_runs"]-recon27))

    v28=build_recursive_residual_input_v28(
        raw,model,jitter_px=jitter,gain=gain,source_prefix="SYNTH"
    )
    recon28=v28["initial_model_runs"].copy()
    for component in v28["nuisance_components"].values():
        recon28+=component
    err28=float(np.linalg.norm(v28["raw_runs"]-recon28))

    assert err27>1e-4
    assert err28<1e-12
    assert err28<err27*1e-6


def test_v28_gain_component_uses_shifted_not_unshifted_model():
    raw,model,jitter,gain=_case(jitter_amp=0.35)
    out=build_recursive_residual_input_v28(raw,model,jitter_px=jitter,gain=gain)
    shifted=shift_rows_fractional(model,jitter)
    expected=(gain[:,None]-1.0)*shifted
    assert np.allclose(out["nuisance_components"]["gain_after_jitter"],expected)


def test_v28_bad_pixel_mask_is_applied_after_exact_forward_components():
    raw,model,jitter,gain=_case()
    mask=np.zeros(raw.shape,dtype=bool)
    mask[2,10]=True
    mask[:,20]=True
    out=build_recursive_residual_input_v28(
        raw,model,jitter_px=jitter,gain=gain,bad_pixel_mask=mask
    )
    assert out["raw_runs"].shape[1]==raw.shape[1]-2
    assert out["receipt"]["universally_good_channels"]==raw.shape[1]-2


def test_v28_large_jitter_fails_closed():
    raw,model,jitter,gain=_case(jitter_amp=0.42)
    jitter=jitter.copy(); jitter[0]=2.5
    try:
        build_recursive_residual_input_v28(raw,model,jitter_px=jitter,gain=gain)
    except ValueError as exc:
        assert "exact-instrument gate" in str(exc)
    else:
        raise AssertionError("large jitter accepted")


def test_v28_commitments_are_mutation_sensitive():
    raw,model,jitter,gain=_case()
    a=build_recursive_residual_input_v28(raw,model,jitter_px=jitter,gain=gain)
    raw2=raw.copy(); raw2[0,0]+=1e-6
    b=build_recursive_residual_input_v28(raw2,model,jitter_px=jitter,gain=gain)
    assert a["receipt"]["commitments"]["raw_sha256"]!=b["receipt"]["commitments"]["raw_sha256"]
    assert a["receipt"]["packet_sha256"]!=b["receipt"]["packet_sha256"]
