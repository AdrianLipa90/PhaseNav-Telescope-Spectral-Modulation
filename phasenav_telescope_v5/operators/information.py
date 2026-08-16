"""Canonical information/intention operator."""
from phasenav_telescope.invariants import KAPPA_INFORMATION, intention_information_complex

def information_operator(phase):
    """Return kappa * exp(i*phase), with kappa = ln(2)/(24*pi)."""
    return intention_information_complex(phase)

__all__=["KAPPA_INFORMATION","information_operator"]
