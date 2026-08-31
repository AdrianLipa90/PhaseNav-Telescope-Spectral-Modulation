import numpy as np
import pytest

from phasenav_telescope.core import SpectralInputError
from phasenav_telescope.instrument import SpectrographProfile, simulate_instrument
from phasenav_telescope.joint_reconstruction_holdout_v12 import (
    NULL_SEEDS_V12,
    SIGNAL_SEEDS_V12,
)
from phasenav_telescope.joint_reconstruction_v12 import (
    estimate_joint_source_amplitudes,
    joint_source_design,
    polynomial_nuisance_basis,
)
from phasenav_telescope.modulation import mix_coded_sources
from phasenav_telescope.synthetic import overlapping_templates
from phasenav_telescope.unified_modulation import unified_modulation_codes
from phasenav_telescope_v5.reconstruction.joint import (
    estimate_joint_source_amplitudes as canonical_joint_fit,
)


def test_joint_fit_exact_and_nuisance_invariant():
    rng = np.random.default_rng(20260831)
    n_frames, n_bands, n_sources = 19, 31, 2
    source_design = rng.normal(size=(n_sources, n_frames, n_bands))
    u = np.linspace(-1.0, 1.0, n_bands)
    nuisance = np.stack([np.ones(n_bands), u, u * u], axis=1)
    truth = np.asarray([0.9, 0.07])
    coeff_a = rng.normal(size=(n_frames, nuisance.shape[1]))
    coeff_b = rng.normal(size=(n_frames, nuisance.shape[1]))
    source = np.einsum("s,stb->tb", truth, source_design)

    fit_a = estimate_joint_source_amplitudes(
        source + coeff_a @ nuisance.T, source_design, nuisance
    )
    fit_b = estimate_joint_source_amplitudes(
        source + coeff_b @ nuisance.T, source_design, nuisance
    )
    assert np.max(np.abs(fit_a - truth)) < 1e-12
    assert np.max(np.abs(fit_b - truth)) < 1e-12
    assert np.max(np.abs(fit_a - fit_b)) < 1e-12


def test_joint_fit_ideal_instrument_recovers_repo_signal():
    n_frames, n_bands, depth = 48, 144, 0.35
    templates = overlapping_templates(n_bands)
    truth = np.asarray([1.0, 0.06])
    codes, _, _ = unified_modulation_codes(2, n_frames, n_bands)
    signal = mix_coded_sources(templates, truth, codes, modulation_depth=depth)
    u = np.linspace(-1.0, 1.0, n_bands)
    coeff = np.column_stack([
        np.sin(np.linspace(0.0, 2.0, n_frames)),
        np.cos(np.linspace(0.0, 1.0, n_frames)),
        np.linspace(-0.2, 0.2, n_frames),
    ])
    continuum = coeff[:, 0, None] + coeff[:, 1, None] * u + coeff[:, 2, None] * u * u
    profile = SpectrographProfile(
        lsf_sigma_px=0.0,
        temporal_memory=0.0,
        wavelength_jitter_sigma_px=0.0,
        gain_drift_fraction=0.0,
        bad_pixel_fraction=0.0,
        read_noise_sigma=0.0,
        shot_noise_scale=0.0,
        correlated_noise=0.0,
    )
    observation, meta = simulate_instrument(signal + continuum, seed=991, profile=profile)
    design = joint_source_design(templates, codes, depth, profile)
    nuisance = polynomial_nuisance_basis(n_bands, profile)
    fit, receipt = canonical_joint_fit(
        observation,
        design,
        nuisance,
        ~meta["bad_pixel_mask"],
        return_receipt=True,
    )
    assert np.max(np.abs(fit - truth)) < 1e-11
    assert receipt["variance_oracle_used"] is False
    assert receipt["hidden_simulator_metadata_used"] is False
    assert receipt["source_normal_condition"] < 1e10


def test_joint_fit_fails_closed_on_degenerate_source_design():
    rng = np.random.default_rng(7)
    source = rng.normal(size=(1, 12, 24))
    source_design = np.concatenate([source, source], axis=0)
    observation = rng.normal(size=(12, 24))
    u = np.linspace(-1.0, 1.0, 24)
    nuisance = np.stack([np.ones(24), u, u * u], axis=1)
    with pytest.raises(SpectralInputError, match="ill-conditioned"):
        estimate_joint_source_amplitudes(observation, source_design, nuisance)


def test_v12_preregistered_seed_banks_are_disjoint_and_frozen_size():
    assert len(SIGNAL_SEEDS_V12) == 24
    assert len(NULL_SEEDS_V12) == 24
    assert not (set(SIGNAL_SEEDS_V12) & set(NULL_SEEDS_V12))
