import numpy as np

from phasenav_telescope.instrument import SpectrographProfile
from phasenav_telescope.joint_orthogonal_receiver_v16 import joint_orthogonal_receiver_components
from phasenav_telescope.synthetic import overlapping_templates


def test_v16_components_are_finite_and_shape_consistent():
    templates = overlapping_templates(256)
    packet = joint_orthogonal_receiver_components(
        templates,
        n_frames=64,
        n_bands=256,
        profile=SpectrographProfile(),
    )
    assert packet["codes"].shape == (2, 64, 256)
    assert packet["source_design"].shape == (2, 64, 256)
    assert packet["nuisance_basis"].shape == (256, 3)
    assert np.all(np.isfinite(packet["codes"]))
    assert np.all(np.isfinite(packet["source_design"]))
    assert np.all(np.isfinite(packet["nuisance_basis"]))


def test_v16_source_codes_keep_frozen_separability_target():
    templates = overlapping_templates(256)
    packet = joint_orthogonal_receiver_components(templates, n_frames=64, n_bands=256)
    codes = packet["codes"]
    gram = np.einsum("stb,rtb->sr", codes, codes) / (codes.shape[1] * codes.shape[2])
    offdiag = gram - np.eye(2)
    assert np.max(np.abs(offdiag)) < 1e-4
