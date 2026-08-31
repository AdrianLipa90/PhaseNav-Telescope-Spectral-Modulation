import numpy as np
import pytest

from phasenav_telescope.observational_contract_v18 import make_observational_contract
from phasenav_telescope_v5.data.receiver_adapter import (
    conservative_good_channel_mask,
    receiver_ready_observation,
)


def test_v18_receiver_adapter_rejects_channel_bad_in_any_frame():
    flux = np.ones((4, 16), dtype=float)
    mask = np.zeros((4, 16), dtype=bool)
    mask[2, 5] = True
    c = make_observational_contract(flux, np.linspace(500, 515, 16), bad_pixel_mask=mask)
    good = conservative_good_channel_mask(c)
    assert good.shape == (16,)
    assert not good[5]
    assert np.sum(good) == 15


def test_v18_receiver_adapter_returns_current_v12_shapes():
    flux = np.arange(64, dtype=float).reshape(4, 16)
    c = make_observational_contract(flux, np.linspace(500, 515, 16))
    observation, good = receiver_ready_observation(c)
    assert observation.shape == (4, 16)
    assert good.shape == (16,)
    assert np.all(good)


def test_v18_receiver_adapter_fails_on_implicit_ensemble_collapse():
    c = make_observational_contract(
        np.ones((2, 4, 16), dtype=float),
        np.linspace(500, 515, 16),
    )
    with pytest.raises(ValueError, match="requires one"):
        receiver_ready_observation(c)
