import numpy as np

from phasenav_telescope.conjugate_zeta_v9 import (
    RIEMANN_ZEROS_V9_CONJUGATE_CLOSED,
    conjugation_covariance_residual,
    unified_operator_field_conjugate_zeta_v9,
    zeta_conjugate_symmetric_complex,
)
from phasenav_telescope.conjugate_zeta_holdout_v9 import (
    CALIBRATION_SEEDS_V9,
    HOLDOUT_SEEDS_V9,
    COVARIANCE_RESIDUAL_MAX,
    covariance_probe_points,
)
from phasenav_telescope.invariants import RIEMANN_ZEROS_V3


def test_root_set_is_closed_under_conjugation():
    roots = RIEMANN_ZEROS_V9_CONJUGATE_CLOSED
    assert roots.size == 2 * RIEMANN_ZEROS_V3.size
    for root in roots:
        assert np.any(np.isclose(roots, np.conjugate(root), rtol=0.0, atol=1e-14))


def test_conjugation_covariance_is_machine_precision():
    residual = conjugation_covariance_residual(covariance_probe_points())
    assert residual <= COVARIANCE_RESIDUAL_MAX


def test_direct_conjugation_identity():
    points = np.asarray([0.33 + 2.7j, 0.71 - 8.9j], dtype=np.complex128)
    lhs = zeta_conjugate_symmetric_complex(np.conjugate(points))
    rhs = np.conjugate(zeta_conjugate_symmetric_complex(points))
    assert np.allclose(lhs, rhs, rtol=2e-15, atol=1e-12)


def test_v9_field_shape_and_finiteness():
    field = unified_operator_field_conjugate_zeta_v9(2, 32)
    assert field.shape == (2, 32, 36)
    assert np.all(np.isfinite(field.real))
    assert np.all(np.isfinite(field.imag))


def test_fresh_v9_seed_sets_are_disjoint_from_v8a_and_each_other():
    v8a = {401, 503, 607, 709, 811, 907, 1009, 1103, 1201, 1301}
    assert set(CALIBRATION_SEEDS_V9).isdisjoint(HOLDOUT_SEEDS_V9)
    assert set(CALIBRATION_SEEDS_V9).isdisjoint(v8a)
    assert set(HOLDOUT_SEEDS_V9).isdisjoint(v8a)
