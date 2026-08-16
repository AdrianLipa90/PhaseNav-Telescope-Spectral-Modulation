import numpy as np
from phasenav_telescope.identifiability_v7 import (
    operator_factor_stack, compose_field, field_to_code,
    identifiability_decomposition, spectral_equivalence_scan,
)


def test_factor_stack_and_code_shapes():
    f=operator_factor_stack(64,1)
    assert np.asarray(f['harmonic']).shape==(64,36)
    code=field_to_code(compose_field(f),192)
    assert code.shape==(64,192)
    assert np.all(np.isfinite(code))


def test_static_factors_are_shift_invariant_in_current_generator():
    r=identifiability_decomposition(8,n_frames=64,n_bands=192)
    for name in ('zeta','tau','plasma'):
        assert r['factor_metrics'][name]['relative_distance'] < 1e-12


def test_shift8_equivalence_emerges_after_instrument():
    r=identifiability_decomposition(8)
    assert r['preinstrument_signed_correlation'] < 0.0
    assert r['postinstrument_signed_correlation'] > 0.55
    assert r['receiver_signed_correlation'] > 0.55


def test_shift53_equivalence_emerges_after_instrument():
    r=identifiability_decomposition(53)
    assert r['preinstrument_signed_correlation'] < 0.0
    assert r['postinstrument_signed_correlation'] > 0.50
    assert r['receiver_signed_correlation'] > 0.50


def test_shift19_remains_polarity_reversed():
    r=identifiability_decomposition(19)
    assert r['receiver_signed_correlation'] < -0.60


def test_scan_schema():
    out=spectral_equivalence_scan(shifts=(8,19,53,56),n_frames=64,n_bands=192)
    assert out['schema']=='PHASENAV_TELESCOPE_IDENTIFIABILITY_EQUIVALENCE_V7'
    assert [r['shift'] for r in out['rows']]==[8,19,53,56]
