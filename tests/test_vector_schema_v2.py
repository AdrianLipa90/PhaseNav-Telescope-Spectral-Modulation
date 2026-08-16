import numpy as np
import pytest

from phasenav_telescope.vector_schema_v2 import (
    SCHEMA, arithmetic_subvector, build_vector_packet_v2,
    instrument_subvector, involution_subvectors, pair_geometry_subvector, schema_contract,
)


def _field(frames=16):
    t=np.arange(frames,dtype=float)[:,None]
    k=np.arange(36,dtype=float)[None,:]
    return (1.0+0.01*k)*np.exp(1j*(0.1*t+0.03*k))


def test_schema_keeps_t36_core_and_typed_subspaces():
    c=schema_contract()
    assert c['schema']==SCHEMA
    assert c['architecture']=='36D_CORE_PLUS_TYPED_RELATIONAL_SUBSPACES'
    assert c['flattening_policy']=='FORBIDDEN_BY_DEFAULT'
    assert c['subspaces']['core_phase_36']['dimension']==36


def test_pair_subvector_has_18_coordinates_per_frame():
    p=pair_geometry_subvector(_field())
    assert p.values.shape==(16,18)
    assert p.dimension==18


def test_swap_basis_is_symmetric_and_antisymmetric():
    f=_field()
    s,a=involution_subvectors(f)
    swapped=f.copy()
    swapped[:,0::2]=f[:,1::2]
    swapped[:,1::2]=f[:,0::2]
    ss,aa=involution_subvectors(swapped)
    assert np.allclose(ss.values,s.values)
    assert np.allclose(aa.values,-a.values)


def test_arithmetic_subvector_preserves_exact_shift_facts():
    a8=arithmetic_subvector(8)
    a56=arithmetic_subvector(56)
    assert a8.epistemic_status=='EXACT'
    assert a8.values[1]==56
    assert a56.values[1]==8


def test_instrument_subvector_is_delta_encoded():
    v=instrument_subvector(rho_pre=-0.2,rho_post=0.6,pair_defect_pre=0.8,pair_defect_post=0.5)
    assert np.allclose(v.values,[-0.2,0.6,0.8,0.8,0.5,-0.3])


def test_packet_validates_without_optional_subspaces():
    p=build_vector_packet_v2(_field())
    p.validate()
    assert p.schema==SCHEMA
    assert p.recurrence is None and p.arithmetic is None and p.instrument is None


def test_packet_rejects_non_t36_field():
    with pytest.raises(Exception):
        build_vector_packet_v2(np.ones((8,35),dtype=complex))
