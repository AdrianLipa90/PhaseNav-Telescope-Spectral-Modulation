import numpy as np

from phasenav_telescope.vector_algebra_v2 import (
    pair_analysis, pair_synthesis, pair_swap, symmetric_projector,
    antisymmetric_projector, pair_inner_product, algebra_receipt, algebra_contract,
)


def sample(seed=20260816):
    rng=np.random.default_rng(seed)
    return rng.normal(size=(16,36))+1j*rng.normal(size=(16,36))


def test_analysis_synthesis_inverse():
    f=sample(); s,a=pair_analysis(f)
    assert np.allclose(pair_synthesis(s,a),f)


def test_swap_is_involution():
    f=sample(); assert np.allclose(pair_swap(pair_swap(f)),f)


def test_projectors_sum_and_idempotence():
    f=sample(); pp=symmetric_projector(f); pm=antisymmetric_projector(f)
    assert np.allclose(pp+pm,f)
    assert np.allclose(symmetric_projector(pp),pp)
    assert np.allclose(antisymmetric_projector(pm),pm)


def test_projectors_are_orthogonal():
    f=sample(); pp=symmetric_projector(f); pm=antisymmetric_projector(f)
    assert abs(pair_inner_product(pp,pm)) < 1e-10


def test_swap_eigenvalues_in_pair_basis():
    f=sample(); pp=symmetric_projector(f); pm=antisymmetric_projector(f)
    assert np.allclose(pair_swap(pp),pp)
    assert np.allclose(pair_swap(pm),-pm)


def test_pair_transform_preserves_norm():
    f=sample(); s,a=pair_analysis(f)
    assert np.isclose(np.linalg.norm(s)**2+np.linalg.norm(a)**2,np.linalg.norm(f)**2)


def test_receipt_and_contract():
    r=algebra_receipt(sample())
    assert max(r[k] for k in r if k.endswith('residual')) < 1e-12
    assert r['projector_orthogonality'] < 1e-12
    c=algebra_contract(); assert 'X^2 = I' in c['laws']
