"""Canonical modular API for PhaseNav Telescope Spectral Modulation.

The package layout is organized by physical/operator responsibility. The tested
legacy package ``phasenav_telescope`` remains available as a compatibility layer
while this package is the canonical public import surface for V5+ development.
"""
from .operators.information import KAPPA_INFORMATION, information_operator
from .modulation.unified_field import unified_operator_field
from .modulation.t36_projection import unified_modulation_codes
from .instrument.forward_model import SpectrographProfile, simulate_instrument
from .reconstruction.gls import estimate_dynamic_amplitudes_gls

__all__ = [
    "KAPPA_INFORMATION", "information_operator", "unified_operator_field",
    "unified_modulation_codes", "SpectrographProfile", "simulate_instrument",
    "estimate_dynamic_amplitudes_gls",
]
