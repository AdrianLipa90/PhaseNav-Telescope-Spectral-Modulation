import numpy as np
import pytest

from phasenav_telescope_v5.analysis.relational_phase_observation import (
    PhaseIdentifiability,
    RelationalObservationError,
    RelationalSpectralObservable,
    observable_phase_jacobian,
    phase_identifiability,
    typed_relational_spectral_subspace,
)


def test_typed_observation_subspace_is_not_flattened_into_t36():
    obs = RelationalSpectralObservable(
        frequency=2.0,
        intensity=3.0,
        phase=0.4,
        linewidth=0.1,
        coherence=0.9,
    )
    packet = typed_relational_spectral_subspace(obs)
    assert packet["type"] == "relational_spectral_observation_5"
    assert packet["flatten_into_core_phase_36"] is False
    assert np.asarray(packet["values"]).shape == (5,)


def test_central_difference_observable_phase_jacobian():
    # Two phase coordinates, three observables.
    plus = np.array([[1.1, 2.2, 3.3], [4.2, 5.4, 6.6]])
    minus = np.array([[0.9, 1.8, 2.7], [3.8, 4.6, 5.4]])
    jac = observable_phase_jacobian(plus, minus, 0.1)
    assert jac.shape == (3, 2)
    assert jac[:, 0] == pytest.approx([1.0, 2.0, 3.0])
    assert jac[:, 1] == pytest.approx([2.0, 4.0, 6.0])


def test_full_rank_phase_identifiability_passes_declared_cycle_rank():
    jac = np.array(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [2.0, -1.0],
            [0.5, 0.25],
        ]
    )
    covariance = np.diag([1.0, 2.0, 1.5, 1.0, 0.5])
    report = phase_identifiability(
        jac,
        cycle_rank=2,
        covariance=covariance,
    )
    assert isinstance(report, PhaseIdentifiability)
    assert report.jacobian_rank == 2
    assert report.fisher_rank == 2
    assert report.fully_identifiable


def test_rank_deficiency_fails_identifiability_without_throwing():
    jac = np.array(
        [
            [1.0, 2.0],
            [2.0, 4.0],
            [-1.0, -2.0],
            [0.5, 1.0],
            [3.0, 6.0],
        ]
    )
    report = phase_identifiability(jac, cycle_rank=2)
    assert report.jacobian_rank == 1
    assert report.fisher_rank == 1
    assert not report.fully_identifiable


def test_cycle_rank_zero_is_trivially_identifiable():
    jac = np.array([[0.0], [0.0], [0.0]])
    report = phase_identifiability(jac, cycle_rank=0)
    assert report.fully_identifiable


@pytest.mark.parametrize(
    "observable",
    [
        RelationalSpectralObservable(1.0, -1.0, 0.0, 0.1, 0.9),
        RelationalSpectralObservable(1.0, 1.0, 0.0, -0.1, 0.9),
        RelationalSpectralObservable(1.0, 1.0, 0.0, 0.1, 1.1),
    ],
)
def test_observation_domain_checks_fail_closed(observable):
    with pytest.raises(RelationalObservationError):
        observable.as_vector()


@pytest.mark.parametrize(
    "call",
    [
        lambda: observable_phase_jacobian([[1.0]], [[0.0]], 0.0),
        lambda: phase_identifiability([[1.0]], cycle_rank=2),
        lambda: phase_identifiability(
            [[1.0], [0.0]],
            cycle_rank=1,
            covariance=[[1.0, 2.0], [2.0, 1.0]],
        ),
    ],
)
def test_analysis_domains_fail_closed(call):
    with pytest.raises(RelationalObservationError):
        call()
