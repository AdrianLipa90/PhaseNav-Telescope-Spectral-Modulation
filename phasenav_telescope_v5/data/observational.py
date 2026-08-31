"""Canonical V18 observational spectroscopy data surface."""
from phasenav_telescope.observational_contract_v18 import (
    ObservationalSpectralContract,
    linear_wavelength_axis,
    load_fits_observational_contract,
    log10_wavelength_axis,
    make_observational_contract,
    variance_from_inverse_variance,
)

__all__ = [
    "ObservationalSpectralContract",
    "make_observational_contract",
    "linear_wavelength_axis",
    "log10_wavelength_axis",
    "variance_from_inverse_variance",
    "load_fits_observational_contract",
]
